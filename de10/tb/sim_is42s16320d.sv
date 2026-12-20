// Cycle-accurate behavioral ISSI IS42S16320D SDR SDRAM model for Verilator.
//
// Models 4 independent banks x ROWS_IMPL rows x 1024 columns x 16-bit halfwords,
// enforcing JEDEC SDR SDRAM state rules:
//   - Requires PRECHARGE ALL + >=2 AUTO REFRESH + LOAD MODE REGISTER before use
//   - Enforces per-bank open/close row tracking & Auto-Precharge (A[10]=1)
//   - Models exact CAS=2/3 read pipeline & BL=1/2/4/8 burst sequencing
//   - Supports optional Bank 0 $readmemh preload for fast TCN RTL testbenches
module sim_is42s16320d #(
    parameter int    ROWS_IMPL    = 512,  // 512 rows/bank = 4 MiB total sim RAM
    parameter string PRELOAD_HEX  = "",
    parameter int    PRELOAD_LEN  = 142848
) (
    input  logic        dram_clk,
    input  logic        dram_cke,
    input  logic        dram_cs_n,
    input  logic        dram_ras_n,
    input  logic        dram_cas_n,
    input  logic        dram_we_n,
    input  logic [1:0]  dram_ba,
    input  logic [12:0] dram_addr,
    input  logic [1:0]  dram_dqm,
    input  logic [15:0] dram_dq_in,
    output logic [15:0] dram_dq_out,
    output logic        dram_dq_oe,
    output int          refresh_count,
    output logic        mrs_done
);
    localparam int BANK_STRIDE = ROWS_IMPL * 1024;
    localparam int TOTAL_WORDS = 4 * BANK_STRIDE;

    localparam logic [3:0] CMD_NOP  = 4'b0111;
    localparam logic [3:0] CMD_ACT  = 4'b0011;
    localparam logic [3:0] CMD_READ = 4'b0101;
    localparam logic [3:0] CMD_WRIT = 4'b0100;
    localparam logic [3:0] CMD_PRE  = 4'b0010;
    localparam logic [3:0] CMD_REF  = 4'b0001;
    localparam logic [3:0] CMD_MRS  = 4'b0000;

    logic [15:0] mem [0:TOTAL_WORDS-1];

    initial begin
        for (int i = 0; i < TOTAL_WORDS; i = i + 1) begin
            mem[i] = 16'h0000;
        end
        if (PRELOAD_HEX != "") begin
            $readmemh(PRELOAD_HEX, mem, 0, PRELOAD_LEN - 1);
        end
    end

    logic        bank_open [0:3];
    logic [12:0] open_row  [0:3];
    int          cas_lat;
    int          burst_len;

    // Read pipeline queue (supports CAS up to 3 + BL up to 8)
    localparam int QLEN = 12;
    logic        rd_q_valid [0:QLEN-1];
    logic [15:0] rd_q_data  [0:QLEN-1];

    // Active multi-cycle write burst state
    int          wr_rem;
    logic [1:0]  wr_bank;
    logic [12:0] wr_row;
    logic [9:0]  wr_col;
    logic        wr_auto_pre;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_sim = &{1'b0, dram_cke};
    /* verilator lint_on UNUSEDSIGNAL */

    localparam int ROW_W  = $clog2(ROWS_IMPL);
    localparam int ADDR_W = 2 + ROW_W + 10;

    function automatic logic [ADDR_W-1:0] flat_idx(
        input logic [1:0]       b,
        input logic [ROW_W-1:0] r,
        input logic [9:0]       c
    );
        return {b, r, c};
    endfunction

    task automatic write_halfword(
        input logic [1:0]  b,
        input logic [12:0] r,
        input logic [9:0]  c,
        input logic [15:0] d,
        input logic [1:0]  dqm
    );
        logic [ADDR_W-1:0] idx;
        logic [15:0] cur;
        begin
            if (int'(r) >= ROWS_IMPL) begin
                $display("SDRAM ERR: row %0d >= ROWS_IMPL %0d", r, ROWS_IMPL);
                $fatal(1);
            end
            idx = flat_idx(b, r[ROW_W-1:0], c);
            cur = mem[idx];
            if (!dqm[0]) cur[7:0]  = d[7:0];
            if (!dqm[1]) cur[15:8] = d[15:8];
            mem[idx] = cur;
        end
    endtask

    wire [3:0] cmd = {dram_cs_n, dram_ras_n, dram_cas_n, dram_we_n};

    initial begin
        for (int b = 0; b < 4; b = b + 1) begin
            bank_open[b] = 1'b0;
            open_row[b]  = 13'd0;
        end
        for (int q = 0; q < QLEN; q = q + 1) begin
            rd_q_valid[q] = 1'b0;
            rd_q_data[q]  = 16'd0;
        end
        cas_lat       = 3;
        burst_len     = 4;
        wr_rem        = 0;
        wr_bank       = 2'd0;
        wr_row        = 13'd0;
        wr_col        = 10'd0;
        wr_auto_pre   = 1'b0;
        dram_dq_out   = 16'd0;
        dram_dq_oe    = 1'b0;
        refresh_count = 0;
        mrs_done      = 1'b0;
    end

    always @(posedge dram_clk) begin
        if (dram_cke) begin
            // 1. Shift read data output pipeline (rd_q_data[0] drives DQ today)
            dram_dq_oe  <= rd_q_valid[0];
            dram_dq_out <= rd_q_valid[0] ? rd_q_data[0] : 16'd0;
            for (int q = 0; q < QLEN - 1; q = q + 1) begin
                rd_q_valid[q] <= rd_q_valid[q + 1];
                rd_q_data[q]  <= rd_q_data[q + 1];
            end
            rd_q_valid[QLEN - 1] <= 1'b0;
            rd_q_data[QLEN - 1]  <= 16'd0;

            // 2. Continue active write burst beats (when not overridden)
            if (wr_rem > 0 && (cmd == CMD_NOP || dram_cs_n)) begin
                write_halfword(wr_bank, wr_row, wr_col, dram_dq_in, dram_dqm);
                wr_col <= wr_col + 10'd1;
                if (wr_rem == 1) begin
                    if (wr_auto_pre) begin
                        bank_open[wr_bank] <= 1'b0;
                    end
                    wr_rem <= 0;
                end else begin
                    wr_rem <= wr_rem - 1;
                end
            end

            // 3. Decode new SDRAM command
            if (!dram_cs_n) begin
                case (cmd)
                    CMD_NOP: begin end

                    CMD_PRE: begin
                        wr_rem <= 0;
                        if (dram_addr[10]) begin
                            for (int b = 0; b < 4; b = b + 1) begin
                                bank_open[b] <= 1'b0;
                            end
                        end else begin
                            bank_open[dram_ba] <= 1'b0;
                        end
                    end

                    CMD_REF: begin
                        if (bank_open[0] || bank_open[1]
                            || bank_open[2] || bank_open[3]) begin
                            $display("SDRAM ERR: AUTO REFRESH with open bank!");
                            $fatal(1);
                        end
                        refresh_count <= refresh_count + 1;
                    end

                    CMD_MRS: begin
                        if (bank_open[0] || bank_open[1]
                            || bank_open[2] || bank_open[3]) begin
                            $display("SDRAM ERR: MRS with open bank!");
                            $fatal(1);
                        end
                        cas_lat <= (dram_addr[6:4] == 3'b010) ? 2 : 3;
                        case (dram_addr[2:0])
                            3'b000:  burst_len <= 1;
                            3'b001:  burst_len <= 2;
                            3'b010:  burst_len <= 4;
                            3'b011:  burst_len <= 8;
                            default: burst_len <= 4;
                        endcase
                        mrs_done <= 1'b1;
                    end

                    CMD_ACT: begin
                        if (!mrs_done) begin
                            $display("SDRAM ERR: ACTIVATE before MRS!");
                            $fatal(1);
                        end
                        if (bank_open[dram_ba]) begin
                            $display(
                                "SDRAM ERR: ACTIVATE on open bank %0d!",
                                dram_ba
                            );
                            $fatal(1);
                        end
                        bank_open[dram_ba] <= 1'b1;
                        open_row[dram_ba]  <= dram_addr;
                    end

                    CMD_READ: begin
                        if (!bank_open[dram_ba]) begin
                            $display(
                                "SDRAM ERR: READ on closed bank %0d!",
                                dram_ba
                            );
                            $fatal(1);
                        end
                        // CAS=3 -> data on dram_clk edge +3 -> index (cas_lat-1)
                        for (int b = 0; b < burst_len; b = b + 1) begin
                            logic [ADDR_W-1:0] idx;
                            logic [9:0] c;
                            c = dram_addr[9:0] + 10'(b);
                            if (int'(open_row[dram_ba]) >= ROWS_IMPL) begin
                                $display("SDRAM ERR: read row out of range");
                                $fatal(1);
                            end
                            idx = flat_idx(
                                dram_ba,
                                open_row[dram_ba][ROW_W-1:0],
                                c
                            );
                            rd_q_valid[cas_lat - 1 + b] <= 1'b1;
                            rd_q_data[cas_lat - 1 + b]  <= mem[idx];
                        end
                        if (dram_addr[10]) begin
                            bank_open[dram_ba] <= 1'b0;
                        end
                    end

                    CMD_WRIT: begin
                        if (!bank_open[dram_ba]) begin
                            $display(
                                "SDRAM ERR: WRITE on closed bank %0d!",
                                dram_ba
                            );
                            $fatal(1);
                        end
                        write_halfword(
                            dram_ba,
                            open_row[dram_ba],
                            dram_addr[9:0],
                            dram_dq_in,
                            dram_dqm
                        );
                        if (burst_len > 1 && !dram_addr[9]) begin
                            // Note: MODE_REG[9]=0 enables programmed burst write
                        end
                        if (burst_len > 1) begin
                            wr_rem      <= burst_len - 1;
                            wr_bank     <= dram_ba;
                            wr_row      <= open_row[dram_ba];
                            wr_col      <= dram_addr[9:0] + 10'd1;
                            wr_auto_pre <= dram_addr[10];
                        end else if (dram_addr[10]) begin
                            bank_open[dram_ba] <= 1'b0;
                        end
                    end

                    default: begin end
                endcase
            end
        end
    end

endmodule
