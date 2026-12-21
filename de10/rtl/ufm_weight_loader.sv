// Power-On MAX 10 UFM Flash Boot Copier & Host JTAG-UART Model Ingestion Sink.
//
// Reads a self-describing 32-bit "CW12" model image from either:
//   1. On-chip MAX 10 User Flash Memory (ufm_rom IP) automatically at power-on
//      once SDRAM initialization completes (~20 ms total boot time), OR
//   2. Host JTAG-UART stream (host_load_start / host_word_*) for fast volatile
//      .sof model loading and hot-swapping without erasing flash.
//
// Image format (32-bit words, matching pack_de10_roms.py):
//   [0]                 0x43573132 ("CW12" magic; 0xFFFFFFFF blank UFM aborts)
//   [1]                 N_w64 (number of 64-bit SDRAM Bank 0 weight words)
//   [2]                 N_bm  (number of M9K bias_rom / mult_rom channels)
//   [3]                 Expected 32-bit rotate-left-1 XOR payload digest
//   [4 .. +2*N_w64-1]   SDRAM Bank 0 weights (lo32, hi32 per 64-bit word)
//   [.. +N_bm-1]        On-chip M9K bias_rom (32-bit)
//   [.. +N_bm-1]        On-chip M9K mult_rom (16-bit in [15:0])
//   [.. +255]           On-chip M9K desc_rom (64 x 128-bit, 4 words each)
module ufm_weight_loader #(
    parameter bit          SIM_SKIP_UFM     = 1'b1,
    parameter              SIM_UFM_HEX      = "rom/weights_ufm_32b.hex",
    parameter int          SIM_UFM_WORDS    = 80244,
    parameter logic [31:0] SIM_DEFAULT_HASH = 32'hA633_A439
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         sdram_init_done,

    // Host JTAG-UART override stream ("B" start pulse + "L"/"U" 32-bit words)
    input  logic         host_load_start,
    input  logic [31:0]  host_word_data,
    input  logic         host_word_valid,
    output logic         host_word_ready,

    // SDRAM Controller Port 0: 64-bit Bank 0 Weight Loader + Cache Flush
    output logic         ldr_valid,
    input  logic         ldr_ready,
    output logic         ldr_we,
    output logic [15:0]  ldr_addr,
    output logic [63:0]  ldr_wdata,
    input  logic         ldr_done,
    output logic         w_cache_flush,

    // On-Chip M9K tcn_roms Write Interface (Bias, Mult, Layer Descriptors)
    output logic         tbl_bias_we,
    output logic         tbl_mult_we,
    output logic [12:0]  tbl_bm_waddr,
    output logic [31:0]  tbl_bias_wdata,
    output logic [15:0]  tbl_mult_wdata,
    output logic         tbl_desc_we,
    output logic [5:0]   tbl_desc_waddr,
    output logic [127:0] tbl_desc_wdata,

    // Status outputs
    output logic         busy,
    output logic         model_ready,
    output logic [31:0]  model_hash
);
    localparam logic [31:0] UFM_MAGIC     = 32'h4357_3132;
    localparam logic [31:0] UFM_HASH_INIT = 32'h811C_9DC5;

    // -----------------------------------------------------------------------
    // 1. On-Chip Flash IP (Hardware) or Behavioral UFM Array (Simulation)
    // -----------------------------------------------------------------------
    logic [16:0] ufm_addr;
    logic        ufm_read;
    logic [31:0] ufm_readdata;
    logic        ufm_waitrequest;
    logic        ufm_readdatavalid;

`ifdef SIMULATION
    generate
        if (SIM_SKIP_UFM) begin : gen_sim_skip
            assign ufm_readdata      = 32'hFFFF_FFFF;
            assign ufm_waitrequest   = 1'b0;
            assign ufm_readdatavalid = 1'b0;
            /* verilator lint_off UNUSEDSIGNAL */
            wire unused_ufm_skip = &{1'b0, ufm_addr, ufm_read, SIM_UFM_WORDS};
            /* verilator lint_on UNUSEDSIGNAL */
        end else begin : gen_sim_ufm
            localparam int SIM_AW = $clog2(
                SIM_UFM_WORDS > 2 ? SIM_UFM_WORDS : 2
            );
            logic [31:0] sim_ufm_mem [0:SIM_UFM_WORDS-1];
            initial begin
                for (int i = 0; i < SIM_UFM_WORDS; i = i + 1) begin
                    sim_ufm_mem[i] = 32'hFFFF_FFFF;
                end
                if (SIM_UFM_HEX != "") begin
                    $readmemh(SIM_UFM_HEX, sim_ufm_mem);
                end
            end

            assign ufm_waitrequest = 1'b0;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    ufm_readdatavalid <= 1'b0;
                    ufm_readdata      <= 32'hFFFF_FFFF;
                end else begin
                    ufm_readdatavalid <= ufm_read;
                    if (ufm_read) begin
                        if ({15'd0, ufm_addr} < SIM_UFM_WORDS) begin
                            ufm_readdata <= sim_ufm_mem[ufm_addr[SIM_AW-1:0]];
                        end else begin
                            ufm_readdata <= 32'hFFFF_FFFF;
                        end
                    end
                end
            end
        end
    endgenerate
`else
    /* verilator lint_off UNUSEDPARAM */
    localparam int UNUSED_SIM_P = SIM_UFM_WORDS ^ int'(SIM_DEFAULT_HASH);
    /* verilator lint_on UNUSEDPARAM */

    ufm_rom u_ufm_rom (
        .clk_clk            (clk),
        .nreset_reset_n     (rst_n),
        .data_address       (ufm_addr),
        .data_read          (ufm_read),
        .data_readdata      (ufm_readdata),
        .data_waitrequest   (ufm_waitrequest),
        .data_readdatavalid (ufm_readdatavalid),
        .data_burstcount    (4'd1)
    );
`endif

    // -----------------------------------------------------------------------
    // 2. Unified 32-Bit Model Stream Ingestion FSM
    // -----------------------------------------------------------------------
    typedef enum logic [3:0] {
        ST_BOOT_WAIT   = 4'd0,
        ST_UFM_REQ     = 4'd1,
        ST_UFM_WAIT    = 4'd2,
        ST_HOST_WAIT   = 4'd3,
        ST_INGEST      = 4'd4,
        ST_SDRAM_REQ   = 4'd5,
        ST_SDRAM_WAIT  = 4'd6,
        ST_ADVANCE     = 4'd7,
        ST_DONE_WAIT   = 4'd8
    } state_t;

    state_t      state;
    logic        src_is_ufm;
    logic [16:0] u_idx;
    logic [31:0] cur_w32;
    logic [31:0] w_lo32_q;
    logic [95:0] desc_lo96_q;

    logic [16:0] end_w_idx;
    logic [16:0] end_bias_idx;
    logic [16:0] end_mult_idx;
    logic [16:0] end_total_idx;

    logic [31:0] expected_hash;
    logic [31:0] running_hash;

    assign ldr_we          = 1'b1;
    assign ldr_valid       = (state == ST_SDRAM_REQ);
    assign ufm_read        = (state == ST_UFM_REQ);
    assign host_word_ready = (state == ST_HOST_WAIT) || (state == ST_DONE_WAIT);
    assign busy            = (state != ST_DONE_WAIT) && (state != ST_HOST_WAIT);
    assign model_hash      = running_hash;

    wire [16:0] w_off = u_idx - 17'd4;
    wire [16:0] b_off = u_idx - end_w_idx;
    wire [16:0] m_off = u_idx - end_bias_idx;
    wire [16:0] d_off = u_idx - end_mult_idx;

    wire [31:0] next_hash = {running_hash[30:0], running_hash[31]} ^ cur_w32;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_ldr = &{1'b0, b_off[16:13], m_off[16:13], d_off[16:8]};
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_BOOT_WAIT;
            src_is_ufm     <= 1'b1;
            ufm_addr       <= 17'd0;
            u_idx          <= 17'd0;
            cur_w32        <= 32'd0;
            w_lo32_q       <= 32'd0;
            desc_lo96_q    <= 96'd0;
            end_w_idx      <= 17'd4;
            end_bias_idx   <= 17'd4;
            end_mult_idx   <= 17'd4;
            end_total_idx  <= 17'd4;
            expected_hash  <= 32'd0;
            running_hash   <= UFM_HASH_INIT;
            ldr_addr       <= 16'd0;
            ldr_wdata      <= 64'd0;
            w_cache_flush  <= 1'b0;
            tbl_bias_we    <= 1'b0;
            tbl_mult_we    <= 1'b0;
            tbl_bm_waddr   <= 13'd0;
            tbl_bias_wdata <= 32'd0;
            tbl_mult_wdata <= 16'd0;
            tbl_desc_we    <= 1'b0;
            tbl_desc_waddr <= 6'd0;
            tbl_desc_wdata <= 128'd0;
            model_ready    <= 1'b0;
        end else begin
            w_cache_flush <= 1'b0;
            tbl_bias_we   <= 1'b0;
            tbl_mult_we   <= 1'b0;
            tbl_desc_we   <= 1'b0;

            if (host_load_start) begin
                src_is_ufm   <= 1'b0;
                u_idx        <= 17'd0;
                running_hash <= UFM_HASH_INIT;
                model_ready  <= 1'b0;
                state        <= ST_HOST_WAIT;
            end else begin
                case (state)
                    ST_BOOT_WAIT: begin
                        if (sdram_init_done) begin
`ifdef SIMULATION
                            if (SIM_SKIP_UFM) begin
                                running_hash <= SIM_DEFAULT_HASH;
                                model_ready  <= 1'b1;
                                state        <= ST_DONE_WAIT;
                            end else begin
                                src_is_ufm <= 1'b1;
                                ufm_addr   <= 17'd0;
                                u_idx      <= 17'd0;
                                state      <= ST_UFM_REQ;
                            end
`else
                            src_is_ufm <= 1'b1;
                            ufm_addr   <= 17'd0;
                            u_idx      <= 17'd0;
                            state      <= ST_UFM_REQ;
`endif
                        end
                    end

                    ST_UFM_REQ: begin
                        if (!ufm_waitrequest) begin
                            state <= ST_UFM_WAIT;
                        end
                    end

                    ST_UFM_WAIT: begin
                        if (ufm_readdatavalid) begin
                            cur_w32 <= ufm_readdata;
                            state   <= ST_INGEST;
                        end
                    end

                    ST_HOST_WAIT: begin
                        if (host_word_valid) begin
                            cur_w32 <= host_word_data;
                            state   <= ST_INGEST;
                        end
                    end

                    ST_INGEST: begin
                        if (u_idx == 17'd0) begin
                            if (cur_w32 != UFM_MAGIC) begin
                                model_ready <= 1'b0;
                                state       <= ST_DONE_WAIT;
                            end else begin
                                state <= ST_ADVANCE;
                            end
                        end else if (u_idx == 17'd1) begin
                            end_w_idx <= 17'd4 + ({1'b0, cur_w32[15:0]} << 1);
                            state     <= ST_ADVANCE;
                        end else if (u_idx == 17'd2) begin
                            end_bias_idx  <= end_w_idx + {3'd0, cur_w32[13:0]};
                            end_mult_idx  <= end_w_idx
                                           + ({2'd0, cur_w32[13:0]} << 1);
                            end_total_idx <= end_w_idx
                                           + ({2'd0, cur_w32[13:0]} << 1)
                                           + 17'd256;
                            state         <= ST_ADVANCE;
                        end else if (u_idx == 17'd3) begin
                            expected_hash <= cur_w32;
                            running_hash  <= UFM_HASH_INIT;
                            state         <= ST_ADVANCE;
                        end else begin
                            running_hash <= next_hash;
                            if (u_idx < end_w_idx) begin
                                if (!w_off[0]) begin
                                    w_lo32_q <= cur_w32;
                                    state    <= ST_ADVANCE;
                                end else begin
                                    ldr_addr  <= w_off[16:1];
                                    ldr_wdata <= {cur_w32, w_lo32_q};
                                    state     <= ST_SDRAM_REQ;
                                end
                            end else if (u_idx < end_bias_idx) begin
                                tbl_bias_we    <= 1'b1;
                                tbl_bm_waddr   <= b_off[12:0];
                                tbl_bias_wdata <= cur_w32;
                                state          <= ST_ADVANCE;
                            end else if (u_idx < end_mult_idx) begin
                                tbl_mult_we    <= 1'b1;
                                tbl_bm_waddr   <= m_off[12:0];
                                tbl_mult_wdata <= cur_w32[15:0];
                                state          <= ST_ADVANCE;
                            end else begin
                                case (d_off[1:0])
                                    2'd0: desc_lo96_q[31:0]  <= cur_w32;
                                    2'd1: desc_lo96_q[63:32] <= cur_w32;
                                    2'd2: desc_lo96_q[95:64] <= cur_w32;
                                    2'd3: begin
                                        tbl_desc_we    <= 1'b1;
                                        tbl_desc_waddr <= d_off[7:2];
                                        tbl_desc_wdata <= {
                                            cur_w32, desc_lo96_q
                                        };
                                    end
                                endcase
                                state <= ST_ADVANCE;
                            end
                        end
                    end

                    ST_SDRAM_REQ: begin
                        if (ldr_ready) begin
                            state <= ST_SDRAM_WAIT;
                        end
                    end

                    ST_SDRAM_WAIT: begin
                        if (ldr_done) begin
                            state <= ST_ADVANCE;
                        end
                    end

                    ST_ADVANCE: begin
                        if ((u_idx >= 17'd4)
                            && (u_idx + 17'd1 >= end_total_idx)) begin
                            w_cache_flush <= 1'b1;
                            model_ready   <= (running_hash == expected_hash);
                            state         <= ST_DONE_WAIT;
                        end else begin
                            u_idx    <= u_idx + 17'd1;
                            ufm_addr <= ufm_addr + 17'd1;
                            if (src_is_ufm) begin
                                state <= ST_UFM_REQ;
                            end else begin
                                state <= ST_HOST_WAIT;
                            end
                        end
                    end

                    ST_DONE_WAIT: begin
                        // Idle until reset or host_load_start ("B\n")
                    end

                    default: state <= ST_DONE_WAIT;
                endcase
            end
        end
    end

endmodule
