// 8-Lane INT8 x INT8 MAC datapath and 3-stage pipelined DSP dyadic
// requantizer + residual skip scaler for the DE10-Lite Causal CW TCN.
// Stage 1 (mul_en):   registered 32x16 & 8x16 DSP multiplies
// Stage 2 (shift_en): registered 64-bit round + arithmetic barrel shifts
// Stage 3 (comb):     residual skip add + symmetric INT8 / INT16 clamp
module tcn_mac8_engine (
    input  logic               clk,

    // 8-lane parallel INT8 x INT8 combinational multiplier array
    input  logic [63:0]        w_word,
    input  logic [63:0]        x_word,
    output logic [127:0]       lane_prods_packed,
    output logic signed [31:0] dot8_sum,

    // Stage 1 (registered DSP multiply) inputs
    input  logic               mul_en,
    input  logic signed [31:0] acc_in,
    input  logic signed [15:0] mult_in,
    input  logic signed [7:0]  res_sample_in,
    input  logic [15:0]        res_mult_in,

    // Stage 2 (registered round + variable arithmetic right-shift)
    input  logic               shift_en,
    input  logic [5:0]         shift_in,
    input  logic [5:0]         res_shift_in,

    // Stage 3 (combinational residual add + clamp from registered shifts)
    input  logic               has_res_in,
    input  logic               relu_in,
    output logic [7:0]         quant_i8_out,
    output logic signed [15:0] head_i16_out
);
    // -----------------------------------------------------------------------
    // 1. 8-Lane INT8 x INT8 Parallel Multiplier + Reduction Tree
    // -----------------------------------------------------------------------
    logic signed [7:0]  wb     [0:7];
    logic signed [7:0]  xb     [0:7];
    logic signed [15:0] prods  [0:7];
    logic signed [16:0] sum_l1 [0:3];
    logic signed [17:0] sum_l2 [0:1];
    logic signed [18:0] sum_l3;

    always_comb begin
        for (int g = 0; g < 8; g = g + 1) begin
            wb[g] = $signed(w_word[8*g +: 8]);
            xb[g] = $signed(x_word[8*g +: 8]);
            prods[g] = wb[g] * xb[g];
            lane_prods_packed[16*g +: 16] = prods[g];
        end
        sum_l1[0] = $signed({prods[0][15], prods[0]})
                  + $signed({prods[1][15], prods[1]});
        sum_l1[1] = $signed({prods[2][15], prods[2]})
                  + $signed({prods[3][15], prods[3]});
        sum_l1[2] = $signed({prods[4][15], prods[4]})
                  + $signed({prods[5][15], prods[5]});
        sum_l1[3] = $signed({prods[6][15], prods[6]})
                  + $signed({prods[7][15], prods[7]});

        sum_l2[0] = $signed({sum_l1[0][16], sum_l1[0]})
                  + $signed({sum_l1[1][16], sum_l1[1]});
        sum_l2[1] = $signed({sum_l1[2][16], sum_l1[2]})
                  + $signed({sum_l1[3][16], sum_l1[3]});

        sum_l3    = $signed({sum_l2[0][17], sum_l2[0]})
                  + $signed({sum_l2[1][17], sum_l2[1]});

        dot8_sum  = {{13{sum_l3[18]}}, sum_l3};
    end

    // -----------------------------------------------------------------------
    // 2. Stage 1: Registered DSP Multiply Stage
    // -----------------------------------------------------------------------
    logic signed [47:0] req_prod_q;
    logic signed [31:0] res_prod_q;

    wire signed [47:0] acc_s48      = {{16{acc_in[31]}}, acc_in};
    wire signed [47:0] mult_s48     = {{32{mult_in[15]}}, mult_in};
    wire signed [31:0] res_samp_s32 = {{24{res_sample_in[7]}}, res_sample_in};
    wire signed [31:0] res_mult_s32 = $signed({16'd0, res_mult_in});

    always_ff @(posedge clk) begin
        if (mul_en) begin
            req_prod_q <= acc_s48 * mult_s48;
            res_prod_q <= res_samp_s32 * res_mult_s32;
        end
    end

    // -----------------------------------------------------------------------
    // 3. Stage 2: Registered Dyadic Round + Variable Arithmetic Barrel Shift
    // -----------------------------------------------------------------------
    logic signed [63:0] comb_prod_s64;
    logic signed [63:0] comb_rbias_s64;
    logic signed [63:0] comb_shifted_s64;
    logic signed [63:0] comb_res_prod_s64;
    logic signed [63:0] comb_res_rbias_s64;
    logic signed [63:0] comb_res_shifted_s64;

    logic signed [63:0] shifted_q;
    logic signed [63:0] res_shifted_q;

    always_comb begin
        comb_prod_s64 = {{16{req_prod_q[47]}}, req_prod_q};
        if (shift_in > 6'd0) begin
            comb_rbias_s64 = 64'sd1 <<< (shift_in - 6'd1);
        end else begin
            comb_rbias_s64 = 64'sd0;
        end
        comb_shifted_s64 = (comb_prod_s64 + comb_rbias_s64) >>> shift_in;

        comb_res_prod_s64 = {{32{res_prod_q[31]}}, res_prod_q};
        if (res_shift_in > 6'd0) begin
            comb_res_rbias_s64 = 64'sd1 <<< (res_shift_in - 6'd1);
        end else begin
            comb_res_rbias_s64 = 64'sd0;
        end
        comb_res_shifted_s64 = (comb_res_prod_s64 + comb_res_rbias_s64)
                             >>> res_shift_in;
    end

    always_ff @(posedge clk) begin
        if (shift_en) begin
            shifted_q     <= comb_shifted_s64;
            res_shifted_q <= comb_res_shifted_s64;
        end
    end

    // -----------------------------------------------------------------------
    // 4. Stage 3: Residual Skip Add & Symmetric INT8 / INT16 Clamp
    // -----------------------------------------------------------------------
    logic signed [63:0] pre_relu_s64;
    logic signed [31:0] base_i8_s32;
    logic signed [63:0] summed_s64;
    logic signed [7:0]  clamped_i8;

    always_comb begin
        if (relu_in && !has_res_in && (shifted_q < 64'sd0)) begin
            pre_relu_s64 = 64'sd0;
        end else begin
            pre_relu_s64 = shifted_q;
        end

        if (pre_relu_s64 > 64'sd32767) begin
            head_i16_out = 16'sd32767;
        end else if (pre_relu_s64 < -64'sd32768) begin
            head_i16_out = $signed(16'h8000);
        end else begin
            head_i16_out = pre_relu_s64[15:0];
        end

        if (relu_in && !has_res_in) begin
            if (pre_relu_s64 > 64'sd127) begin
                base_i8_s32 = 32'sd127;
            end else begin
                base_i8_s32 = pre_relu_s64[31:0];
            end
        end else begin
            if (pre_relu_s64 > 64'sd127) begin
                base_i8_s32 = 32'sd127;
            end else if (pre_relu_s64 < -64'sd127) begin
                base_i8_s32 = -32'sd127;
            end else begin
                base_i8_s32 = pre_relu_s64[31:0];
            end
        end

        if (has_res_in) begin
            summed_s64 = {{32{base_i8_s32[31]}}, base_i8_s32}
                       + res_shifted_q;
            if (relu_in) begin
                if (summed_s64 < 64'sd0) begin
                    clamped_i8 = 8'sd0;
                end else if (summed_s64 > 64'sd127) begin
                    clamped_i8 = 8'sd127;
                end else begin
                    clamped_i8 = summed_s64[7:0];
                end
            end else begin
                if (summed_s64 < -64'sd127) begin
                    clamped_i8 = -8'sd127;
                end else if (summed_s64 > 64'sd127) begin
                    clamped_i8 = 8'sd127;
                end else begin
                    clamped_i8 = summed_s64[7:0];
                end
            end
        end else begin
            summed_s64 = {{32{base_i8_s32[31]}}, base_i8_s32};
            clamped_i8 = base_i8_s32[7:0];
        end

        quant_i8_out = clamped_i8;
    end

endmodule
