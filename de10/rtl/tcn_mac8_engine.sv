// 8-Lane INT8 x INT8 MAC datapath and 2-stage pipelined DSP dyadic
// requantizer + residual skip scaler for the DE10-Lite Causal CW TCN.
// Bit-exact match to pack_de10_roms.py (_requant_scalar and
// _apply_residual_and_clamp).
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

    // Stage 2 (combinational round, arithmetic right-shift, residual, clamp)
    input  logic [5:0]         shift_in,
    input  logic [5:0]         res_shift_in,
    input  logic               has_res_in,
    input  logic               relu_in,
    output logic [7:0]         quant_i8_out,
    output logic signed [15:0] head_i16_out
);
    // -----------------------------------------------------------------------
    // 1. 8-Lane INT8 x INT8 Parallel Multiplier + Reduction Tree
    // -----------------------------------------------------------------------
    logic signed [7:0]  wb    [0:7];
    logic signed [7:0]  xb    [0:7];
    logic signed [15:0] prods [0:7];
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
    // 2. Registered DSP Multiply Stage (breaks 32x16 DSP + shifter path)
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
    // 3. Dyadic Round-Shift, Optional Residual Skip Add, and Symmetric Clamp
    // -----------------------------------------------------------------------
    logic signed [63:0] prod_s64;
    logic signed [63:0] rbias_s64;
    logic signed [63:0] shifted_s64;
    logic signed [63:0] pre_relu_s64;
    logic signed [31:0] base_i8_s32;

    logic signed [63:0] res_prod_s64;
    logic signed [63:0] res_rbias_s64;
    logic signed [63:0] res_shifted_s64;
    logic signed [63:0] summed_s64;
    logic signed [7:0]  clamped_i8;

    always_comb begin
        prod_s64 = {{16{req_prod_q[47]}}, req_prod_q};
        if (shift_in > 6'd0) begin
            rbias_s64 = 64'sd1 <<< (shift_in - 6'd1);
        end else begin
            rbias_s64 = 64'sd0;
        end
        shifted_s64 = (prod_s64 + rbias_s64) >>> shift_in;

        // Pre-residual ReLU only applies when relu_in && !has_res_in
        if (relu_in && !has_res_in && (shifted_s64 < 64'sd0)) begin
            pre_relu_s64 = 64'sd0;
        end else begin
            pre_relu_s64 = shifted_s64;
        end

        // Head INT16 output clamp [-32768, 32767]
        if (pre_relu_s64 > 64'sd32767) begin
            head_i16_out = 16'sd32767;
        end else if (pre_relu_s64 < -64'sd32768) begin
            head_i16_out = $signed(16'h8000);
        end else begin
            head_i16_out = pre_relu_s64[15:0];
        end

        // Base INT8 clamp ([0, 127] if pre-ReLU else [-127, 127])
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

        // Optional dyadic residual skip add + post-add ReLU/INT8 clamp
        res_prod_s64 = {{32{res_prod_q[31]}}, res_prod_q};
        if (res_shift_in > 6'd0) begin
            res_rbias_s64 = 64'sd1 <<< (res_shift_in - 6'd1);
        end else begin
            res_rbias_s64 = 64'sd0;
        end
        res_shifted_s64 = (res_prod_s64 + res_rbias_s64) >>> res_shift_in;

        if (has_res_in) begin
            summed_s64 = {{32{base_i8_s32[31]}}, base_i8_s32}
                       + res_shifted_s64;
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
