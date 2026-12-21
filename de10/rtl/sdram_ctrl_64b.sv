// 64-Bit Multi-Port IS42S16320D SDRAM Controller + Sequential Weight Prefetcher
//
// Bridges the 25 MHz core domain (clk_sys) to the 100 MHz SDRAM domain
// (clk_sdram) across clean CDC boundaries:
//   - Port 0 (ldr_*):   Boot / JTAG weight write & readback into Bank 0.
//   - Port 1 (w_rd_*):  64 x 64-bit dual-clock Gray-FIFO sequential weight
//                       prefetcher (1-cycle hit latency on clk_sys, automatic
//                       4-phase flush + re-seek on non-sequential address).
//   - Port 2 (arena_*): Random 64-bit BL=4 read/write into Bank 1 circular
//                       causal delay-line arena (with 1-cycle zero-masking
//                       bypass for pre-reset causal taps).
//
// Address map (64-bit word aligned to 4 consecutive 16-bit SDRAM columns):
//   Bank 0 (BA=2'b00): row = {5'd0, w_addr[15:8]},     col = {w_addr[7:0], 2'b00}
//   Bank 1 (BA=2'b01): row = {6'd0, arena_addr[14:8]}, col = {arena_addr[7:0], 2'b00}
module sdram_ctrl_64b #(
    parameter int INIT_WAIT_CYCLES  = 20000, // 200 us @ 100 MHz
    parameter int REFRESH_INTERVAL  = 750,   // 7.5 us @ 100 MHz (< 7.8125 us)
    parameter int CAS_LATENCY       = 3,     // 2 or 3
    parameter int READ_CAPTURE_LAT  = 5,     // CAS_LATENCY + 2 (incl dq_in_reg)
    parameter int MAX_WEIGHT_WORDS  = 65536
) (
    // Core client clock domain (25 MHz on hardware)
    input  logic        clk_sys,
    input  logic        rst_sys_n,
    output logic        init_done,

    // Port 0: Boot / Host Weight Loader (Bank 0, 64-bit words)
    input  logic        ldr_valid,
    output logic        ldr_ready,
    input  logic        ldr_we,
    input  logic [15:0] ldr_addr,
    input  logic [63:0] ldr_wdata,
    output logic [63:0] ldr_rdata,
    output logic        ldr_done,

    // Port 1: Cached Sequential / Seekable Weight Reader (Bank 0, 64-bit)
    input  logic        w_cache_flush,
    input  logic        w_rd_req,
    input  logic [15:0] w_rd_addr,
    output logic [63:0] w_rd_data,
    output logic        w_rd_valid,

    // Port 2: Circular Delay-Line Arena Read/Write (Bank 1, 64-bit)
    input  logic        arena_valid,
    output logic        arena_ready,
    input  logic        arena_we,
    input  logic [14:0] arena_addr,
    input  logic [63:0] arena_wdata,
    input  logic        arena_zero_mask,
    output logic [63:0] arena_rdata,
    output logic        arena_done,

    // SDRAM controller clock domain (100 MHz)
    input  logic        clk_sdram,
    input  logic        rst_sdram_n,

    // Physical IS42S16320D SDRAM interface (directional DQ for clean synthesis)
    output logic        dram_cke,
    output logic        dram_cs_n,
    output logic        dram_ras_n,
    output logic        dram_cas_n,
    output logic        dram_we_n,
    output logic [1:0]  dram_ba,
    output logic [12:0] dram_addr,
    output logic [1:0]  dram_dqm,
    input  logic [15:0] dram_dq_in,
    output logic [15:0] dram_dq_out,
    output logic        dram_dq_oe
);
    // SDRAM 4-bit command encodings {cs_n, ras_n, cas_n, we_n}
    localparam logic [3:0] CMD_NOP  = 4'b0111;
    localparam logic [3:0] CMD_ACT  = 4'b0011;
    localparam logic [3:0] CMD_READ = 4'b0101;
    localparam logic [3:0] CMD_WRIT = 4'b0100;
    localparam logic [3:0] CMD_PRE  = 4'b0010;
    localparam logic [3:0] CMD_REF  = 4'b0001;
    localparam logic [3:0] CMD_MRS  = 4'b0000;

    // Mode Register: WB=0 (burst write), Op=00, CAS=2/3, BT=0 (seq), BL=010 (4)
    localparam logic [2:0] MRS_CAS  = (CAS_LATENCY == 2) ? 3'b010 : 3'b011;
    localparam logic [12:0] MODE_REG = {3'b000, 1'b0, 2'b00, MRS_CAS, 1'b0, 3'b010};

    // -----------------------------------------------------------------------
    // Helper Functions: 7-Bit Binary <-> Gray Code (for 64-entry FIFO)
    // -----------------------------------------------------------------------
    function automatic logic [6:0] bin2gray7(input logic [6:0] b);
        return (b >> 1) ^ b;
    endfunction

    function automatic logic [6:0] gray2bin7(input logic [6:0] g);
        logic [6:0] b;
        begin
            b[6] = g[6];
            b[5] = b[6] ^ g[5];
            b[4] = b[5] ^ g[4];
            b[3] = b[4] ^ g[3];
            b[2] = b[3] ^ g[2];
            b[1] = b[2] ^ g[1];
            b[0] = b[1] ^ g[0];
            return b;
        end
    endfunction

    // -----------------------------------------------------------------------
    // Cross-Domain Shared Storage & Handshake Signals
    // -----------------------------------------------------------------------
    // Dual-clock 64 x 64-bit prefetch FIFO storage
    (* ramstyle = "M9K" *) logic [63:0] pf_ram [0:63];

    // Init done (clk_sdram -> clk_sys)
    logic init_done_sd;
    logic init_sync1, init_sync2;
    assign init_done = init_sync2;

    // Single-transaction CDC channel (ldr + arena: clk_sys <-> clk_sdram)
    logic        cmd_req_tog_sys;
    logic        cmd_is_bank1_sys;
    logic        cmd_we_sys;
    logic [15:0] cmd_addr_sys;
    logic [63:0] cmd_wdata_sys;

    logic        cmd_ack_tog_sd;
    logic [63:0] cmd_rdata_sd;

    logic        cmd_ack_sync1, cmd_ack_sync2;
    logic        cmd_req_sync1, cmd_req_sync2;

    // 4-phase prefetch seek/flush handshake (clk_sys <-> clk_sdram)
    logic        seek_req_sys;
    logic [15:0] seek_addr_sys;
    logic        seek_ack_sd;

    logic        seek_ack_sync1, seek_ack_sync2;
    logic        seek_req_sync1, seek_req_sync2;

    // Gray-coded FIFO pointers
    logic [6:0]  pf_rd_bin_sys, pf_rd_gray_sys;
    logic [6:0]  pf_wr_bin_sd,  pf_wr_gray_sd;

    logic [6:0]  pf_wr_gray_sync1, pf_wr_gray_sync2;
    logic [6:0]  pf_rd_gray_sync1, pf_rd_gray_sync2;

    // =======================================================================
    // DOMAIN 1: clk_sys (25 MHz Core Client Side)
    // =======================================================================
    typedef enum logic [1:0] {
        SYS_IDLE      = 2'd0,
        SYS_WAIT_ACK  = 2'd1
    } sys_cmd_state_t;

    sys_cmd_state_t sys_state;
    logic           sys_owner_is_ldr;

    typedef enum logic [1:0] {
        PF_RUN       = 2'd0,
        PF_SEEK_REQ  = 2'd1,
        PF_SEEK_REL  = 2'd2
    } pf_sys_state_t;

    pf_sys_state_t pf_state;
    logic [15:0]   pf_head_addr;
    logic          pf_hold_req;
    logic [15:0]   pf_hold_addr;
    logic          pf_pop_pipe;
    logic [63:0]   pf_ram_rdata;

    wire [6:0] pf_wr_bin_in_sys = gray2bin7(pf_wr_gray_sync2);
    wire [6:0] pf_fill_sys      = (pf_state == PF_RUN)
                                ? (pf_wr_bin_in_sys - pf_rd_bin_sys)
                                : 7'd0;

    wire sys_cmd_idle = (sys_state == SYS_IDLE) && init_done;
    assign ldr_ready   = sys_cmd_idle;
    assign arena_ready = sys_cmd_idle && !ldr_valid;

    // Synchronous M9K read port for prefetch buffer
    wire [5:0] pf_ram_raddr = pf_rd_bin_sys[5:0];
    always_ff @(posedge clk_sys) begin
        pf_ram_rdata <= pf_ram[pf_ram_raddr];
    end

    assign w_rd_data  = pf_ram_rdata;
    assign w_rd_valid = pf_pop_pipe;

    wire active_w_req        = w_rd_req || pf_hold_req;
    wire [15:0] active_w_adr = pf_hold_req ? pf_hold_addr : w_rd_addr;
    wire flush_pf_now        = w_cache_flush || (ldr_valid && ldr_ready && ldr_we);

    always_ff @(posedge clk_sys or negedge rst_sys_n) begin
        if (!rst_sys_n) begin
            init_sync1       <= 1'b0;
            init_sync2       <= 1'b0;
            cmd_ack_sync1    <= 1'b0;
            cmd_ack_sync2    <= 1'b0;
            seek_ack_sync1   <= 1'b0;
            seek_ack_sync2   <= 1'b0;
            pf_wr_gray_sync1 <= 7'd0;
            pf_wr_gray_sync2 <= 7'd0;

            sys_state        <= SYS_IDLE;
            sys_owner_is_ldr <= 1'b0;
            cmd_req_tog_sys  <= 1'b0;
            cmd_is_bank1_sys <= 1'b0;
            cmd_we_sys       <= 1'b0;
            cmd_addr_sys     <= 16'd0;
            cmd_wdata_sys    <= 64'd0;
            ldr_rdata        <= 64'd0;
            ldr_done         <= 1'b0;
            arena_rdata      <= 64'd0;
            arena_done       <= 1'b0;

            pf_state         <= PF_SEEK_REQ;
            seek_req_sys     <= 1'b1;
            seek_addr_sys    <= 16'd0;
            pf_head_addr     <= 16'd0;
            pf_rd_bin_sys    <= 7'd0;
            pf_rd_gray_sys   <= 7'd0;
            pf_hold_req      <= 1'b0;
            pf_hold_addr     <= 16'd0;
            pf_pop_pipe      <= 1'b0;
        end else begin
            // 2-FF CDC synchronizers into clk_sys
            init_sync1       <= init_done_sd;
            init_sync2       <= init_sync1;
            cmd_ack_sync1    <= cmd_ack_tog_sd;
            cmd_ack_sync2    <= cmd_ack_sync1;
            seek_ack_sync1   <= seek_ack_sd;
            seek_ack_sync2   <= seek_ack_sync1;
            pf_wr_gray_sync1 <= pf_wr_gray_sd;
            pf_wr_gray_sync2 <= pf_wr_gray_sync1;

            ldr_done    <= 1'b0;
            arena_done  <= 1'b0;
            pf_pop_pipe <= 1'b0;

            // ---------------------------------------------------------------
            // 1. Single-Transaction Arbiter (Loader + Arena)
            // ---------------------------------------------------------------
            case (sys_state)
                SYS_IDLE: begin
                    if (init_done) begin
                        if (ldr_valid) begin
                            sys_owner_is_ldr <= 1'b1;
                            cmd_is_bank1_sys <= 1'b0;
                            cmd_we_sys       <= ldr_we;
                            cmd_addr_sys     <= ldr_addr;
                            cmd_wdata_sys    <= ldr_wdata;
                            cmd_req_tog_sys  <= ~cmd_req_tog_sys;
                            sys_state        <= SYS_WAIT_ACK;
                        end else if (arena_valid) begin
                            if (!arena_we && arena_zero_mask) begin
                                // 1-cycle zero-mask bypass (no SDRAM trip)
                                arena_rdata <= 64'd0;
                                arena_done  <= 1'b1;
                            end else begin
                                sys_owner_is_ldr <= 1'b0;
                                cmd_is_bank1_sys <= 1'b1;
                                cmd_we_sys       <= arena_we;
                                cmd_addr_sys     <= {1'b0, arena_addr};
                                cmd_wdata_sys    <= arena_wdata;
                                cmd_req_tog_sys  <= ~cmd_req_tog_sys;
                                sys_state        <= SYS_WAIT_ACK;
                            end
                        end
                    end
                end

                SYS_WAIT_ACK: begin
                    if (cmd_ack_sync2 == cmd_req_tog_sys) begin
                        if (sys_owner_is_ldr) begin
                            ldr_rdata <= cmd_rdata_sd;
                            ldr_done  <= 1'b1;
                        end else begin
                            arena_rdata <= cmd_rdata_sd;
                            arena_done  <= 1'b1;
                        end
                        sys_state <= SYS_IDLE;
                    end
                end

                default: sys_state <= SYS_IDLE;
            endcase

            // ---------------------------------------------------------------
            // 2. Weight Prefetch Reader & 4-Phase Seek/Flush Controller
            // ---------------------------------------------------------------
            if (w_rd_req && !pf_hold_req) begin
                pf_hold_req  <= 1'b1;
                pf_hold_addr <= w_rd_addr;
            end

            case (pf_state)
                PF_RUN: begin
                    if (flush_pf_now) begin
                        seek_req_sys   <= 1'b1;
                        seek_addr_sys  <= 16'd0;
                        pf_head_addr   <= 16'd0;
                        pf_rd_bin_sys  <= 7'd0;
                        pf_rd_gray_sys <= 7'd0;
                        pf_state       <= PF_SEEK_REQ;
                    end else if (active_w_req) begin
                        if (active_w_adr != pf_head_addr) begin
                            // Address discontinuity (e.g. new frame addr 0)
                            seek_req_sys   <= 1'b1;
                            seek_addr_sys  <= active_w_adr;
                            pf_head_addr   <= active_w_adr;
                            pf_rd_bin_sys  <= 7'd0;
                            pf_rd_gray_sys <= 7'd0;
                            pf_hold_req    <= 1'b1;
                            pf_hold_addr   <= active_w_adr;
                            pf_state       <= PF_SEEK_REQ;
                        end else if (pf_fill_sys > 7'd0) begin
                            // 1-cycle hit from dual-clock M9K ring buffer
                            pf_pop_pipe    <= 1'b1;
                            pf_hold_req    <= 1'b0;
                            pf_head_addr   <= pf_head_addr + 16'd1;
                            pf_rd_bin_sys  <= pf_rd_bin_sys + 7'd1;
                            pf_rd_gray_sys <= bin2gray7(pf_rd_bin_sys + 7'd1);
                        end else begin
                            // Sequential miss waiting on in-flight prefetch
                            pf_hold_req  <= 1'b1;
                            pf_hold_addr <= active_w_adr;
                        end
                    end
                end

                PF_SEEK_REQ: begin
                    seek_req_sys   <= 1'b1;
                    pf_rd_bin_sys  <= 7'd0;
                    pf_rd_gray_sys <= 7'd0;
                    if (init_done && seek_ack_sync2) begin
                        seek_req_sys <= 1'b0;
                        pf_state     <= PF_SEEK_REL;
                    end
                end

                PF_SEEK_REL: begin
                    if (flush_pf_now) begin
                        seek_req_sys  <= 1'b1;
                        seek_addr_sys <= 16'd0;
                        pf_head_addr  <= 16'd0;
                        pf_state      <= PF_SEEK_REQ;
                    end else if (!seek_ack_sync2) begin
                        pf_state <= PF_RUN;
                    end
                end

                default: pf_state <= PF_SEEK_REQ;
            endcase
        end
    end

    // =======================================================================
    // DOMAIN 2: clk_sdram (100 MHz IS42S16320D Controller & Burst Prefetcher)
    // =======================================================================
    typedef enum logic [3:0] {
        SD_INIT_WAIT   = 4'd0,
        SD_INIT_PRE    = 4'd1,
        SD_INIT_REF    = 4'd2,
        SD_INIT_MRS    = 4'd3,
        SD_IDLE        = 4'd4,
        SD_REFRESH     = 4'd5,
        SD_CMD_ACT     = 4'd6,
        SD_CMD_WRITE   = 4'd7,
        SD_CMD_READ    = 4'd8,
        SD_PF_ACT      = 4'd9,
        SD_PF_BURST    = 4'd10,
        SD_PF_DRAIN    = 4'd11
    } sd_state_t;

    sd_state_t   sd_state;
    logic [15:0] sd_timer;
    logic [3:0]  init_ref_cnt;

    // Periodic auto-refresh timer & debt counter (0..7)
    logic [11:0] ref_timer;
    logic [2:0]  ref_debt;

    // Latched single-command fields
    logic        lat_is_bank1;
    logic        lat_we;
    logic [7:0]  lat_addr;
    logic [63:0] lat_wdata;

    // Weight prefetcher state (clk_sdram)
    logic [15:0] pf_addr_sd;
    logic [3:0]  pf_rem_words;
    logic [1:0]  pf_sub_cyc;

    // Pipelined read-capture shift register & valid pipeline
    localparam int PIPE_MAX = 8;
    logic [PIPE_MAX-1:0] rd_beat_v_pipe;
    logic [PIPE_MAX-1:0] rd_is_pf_pipe;
    logic [PIPE_MAX-1:0] rd_last_b_pipe;
    logic [15:0]         dq_in_reg;
    logic [47:0]         rd_pack_lo;
    logic [1:0]          rd_beat_cnt;

    // Registered SDRAM pin outputs
    logic [3:0]  dram_cmd_q;
    logic        dram_cke_q;
    logic [1:0]  dram_ba_q;
    logic [12:0] dram_addr_q;
    logic [1:0]  dram_dqm_q;
    logic [15:0] dram_dq_out_q;
    logic        dram_dq_oe_q;

    assign dram_cke             = dram_cke_q;
    assign {dram_cs_n, dram_ras_n, dram_cas_n, dram_we_n} = dram_cmd_q;
    assign dram_ba              = dram_ba_q;
    assign dram_addr            = dram_addr_q;
    assign dram_dqm             = dram_dqm_q;
    assign dram_dq_out          = dram_dq_out_q;
    assign dram_dq_oe           = dram_dq_oe_q;

    wire [6:0] pf_rd_bin_in_sd = gray2bin7(pf_rd_gray_sync2);
    wire [6:0] pf_used_sd      = pf_wr_bin_sd - pf_rd_bin_in_sd;
    wire [6:0] pf_free_sd      = 7'd64 - pf_used_sd;
    wire       cmd_pending_sd  = (cmd_req_sync2 != cmd_ack_tog_sd);

    // Compute how many 64-bit words remain before end of current 256-word row
    wire [8:0] words_to_row_end = 9'd256 - {1'b0, pf_addr_sd[7:0]};
    wire [3:0] next_pf_burst    = (words_to_row_end >= 9'd8)
                                ? 4'd8
                                : words_to_row_end[3:0];
    wire       pf_should_stop   = (pf_rem_words == 4'd1)
                                || cmd_pending_sd
                                || seek_req_sync2
                                || (ref_debt > 3'd1);

    // Pure synchronous M9K write port for prefetched 64-bit weight words
    logic        pf_ram_we;
    logic [5:0]  pf_ram_waddr;
    logic [63:0] pf_ram_wdata;

    always_ff @(posedge clk_sdram) begin
        dq_in_reg <= dram_dq_in;
        if (pf_ram_we) begin
            pf_ram[pf_ram_waddr] <= pf_ram_wdata;
        end
    end

    wire beat_arrived  = rd_beat_v_pipe[READ_CAPTURE_LAT - 1];
    wire beat_is_pf    = rd_is_pf_pipe[READ_CAPTURE_LAT - 1];
    wire beat_is_last4 = rd_last_b_pipe[READ_CAPTURE_LAT - 1];

    always_comb begin
        pf_ram_we    = beat_arrived && beat_is_pf && beat_is_last4
                     && !seek_req_sync2 && !seek_ack_sd;
        pf_ram_waddr = pf_wr_bin_sd[5:0];
        pf_ram_wdata = {dq_in_reg, rd_pack_lo};
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_sd = &{
        1'b0,
        rd_beat_v_pipe[PIPE_MAX-1],
        rd_is_pf_pipe[PIPE_MAX-1],
        rd_last_b_pipe[PIPE_MAX-1],
        words_to_row_end[8:4]
    };
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk_sdram or negedge rst_sdram_n) begin
        if (!rst_sdram_n) begin
            cmd_req_sync1    <= 1'b0;
            cmd_req_sync2    <= 1'b0;
            seek_req_sync1   <= 1'b0;
            seek_req_sync2   <= 1'b0;
            pf_rd_gray_sync1 <= 7'd0;
            pf_rd_gray_sync2 <= 7'd0;

            sd_state         <= SD_INIT_WAIT;
            sd_timer         <= 16'd0;
            init_ref_cnt     <= 4'd0;
            init_done_sd     <= 1'b0;
            ref_timer        <= 12'd0;
            ref_debt         <= 3'd0;

            cmd_ack_tog_sd   <= 1'b0;
            cmd_rdata_sd     <= 64'd0;
            lat_is_bank1     <= 1'b0;
            lat_we           <= 1'b0;
            lat_addr         <= 8'd0;
            lat_wdata        <= 64'd0;

            seek_ack_sd      <= 1'b0;
            pf_addr_sd       <= 16'd0;
            pf_wr_bin_sd     <= 7'd0;
            pf_wr_gray_sd    <= 7'd0;
            pf_rem_words     <= 4'd0;
            pf_sub_cyc       <= 2'd0;

            rd_beat_v_pipe   <= '0;
            rd_is_pf_pipe    <= '0;
            rd_last_b_pipe   <= '0;
            rd_pack_lo       <= 48'd0;
            rd_beat_cnt      <= 2'd0;

            dram_cke_q       <= 1'b1;
            dram_cmd_q       <= CMD_NOP;
            dram_ba_q        <= 2'b00;
            dram_addr_q      <= 13'd0;
            dram_dqm_q       <= 2'b11;
            dram_dq_out_q    <= 16'd0;
            dram_dq_oe_q     <= 1'b0;
        end else begin
            // 2-FF CDC synchronizers into clk_sdram
            cmd_req_sync1    <= cmd_req_tog_sys;
            cmd_req_sync2    <= cmd_req_sync1;
            seek_req_sync1   <= seek_req_sys;
            seek_req_sync2   <= seek_req_sync1;
            pf_rd_gray_sync1 <= pf_rd_gray_sys;
            pf_rd_gray_sync2 <= pf_rd_gray_sync1;

            // Default SDRAM pin outputs each cycle: NOP, tri-stated DQ
            dram_cmd_q    <= CMD_NOP;
            dram_dq_oe_q  <= 1'b0;
            dram_dqm_q    <= init_done_sd ? 2'b00 : 2'b11;

            // Shift read-capture delay pipelines
            rd_beat_v_pipe <= {rd_beat_v_pipe[PIPE_MAX-2:0], 1'b0};
            rd_is_pf_pipe  <= {rd_is_pf_pipe[PIPE_MAX-2:0],  1'b0};
            rd_last_b_pipe <= {rd_last_b_pipe[PIPE_MAX-2:0], 1'b0};

            // Assemble incoming 16-bit SDRAM read beats into 64-bit words
            if (beat_arrived) begin
                case (rd_beat_cnt)
                    2'd0: rd_pack_lo[15:0]  <= dq_in_reg;
                    2'd1: rd_pack_lo[31:16] <= dq_in_reg;
                    2'd2: rd_pack_lo[47:32] <= dq_in_reg;
                    2'd3: begin
                        if (!beat_is_pf) begin
                            cmd_rdata_sd <= {dq_in_reg, rd_pack_lo};
                        end else if (!seek_req_sync2 && !seek_ack_sd) begin
                            pf_wr_bin_sd  <= pf_wr_bin_sd + 7'd1;
                            pf_wr_gray_sd <= bin2gray7(pf_wr_bin_sd + 7'd1);
                        end
                    end
                endcase
                rd_beat_cnt <= rd_beat_cnt + 2'd1;
            end

            // Periodic auto-refresh timer (active once initialized)
            if (init_done_sd) begin
                if (ref_timer + 12'd1 >= 12'(REFRESH_INTERVAL)) begin
                    ref_timer <= 12'd0;
                    if (ref_debt < 3'd7) begin
                        ref_debt <= ref_debt + 3'd1;
                    end
                end else begin
                    ref_timer <= ref_timer + 12'd1;
                end
            end

            // 4-phase seek acknowledge when controller is not mid-prefetch
            if (sd_state != SD_PF_ACT
                && sd_state != SD_PF_BURST
                && sd_state != SD_PF_DRAIN) begin
                if (seek_req_sync2) begin
                    pf_wr_bin_sd  <= 7'd0;
                    pf_wr_gray_sd <= 7'd0;
                    pf_addr_sd    <= seek_addr_sys;
                    seek_ack_sd   <= 1'b1;
                end else begin
                    seek_ack_sd <= 1'b0;
                end
            end

            // ---------------------------------------------------------------
            // Main SDRAM Command & Timing FSM
            // ---------------------------------------------------------------
            case (sd_state)
                SD_INIT_WAIT: begin
                    dram_cke_q <= 1'b1;
                    dram_dqm_q <= 2'b11;
                    if ({16'd0, sd_timer} + 32'd1 >= INIT_WAIT_CYCLES) begin
                        sd_timer <= 16'd0;
                        sd_state <= SD_INIT_PRE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                SD_INIT_PRE: begin
                    if (sd_timer == 16'd0) begin
                        dram_cmd_q  <= CMD_PRE;
                        dram_addr_q <= 13'h0400; // A10=1: precharge all banks
                    end
                    if (sd_timer == 16'd2) begin // tRP = 30 ns >= 15 ns
                        sd_timer     <= 16'd0;
                        init_ref_cnt <= 4'd0;
                        sd_state     <= SD_INIT_REF;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                SD_INIT_REF: begin
                    if (sd_timer == 16'd0) begin
                        dram_cmd_q <= CMD_REF;
                    end
                    if (sd_timer == 16'd7) begin // tRFC = 80 ns >= 66 ns
                        sd_timer <= 16'd0;
                        if (init_ref_cnt == 4'd7) begin
                            sd_state <= SD_INIT_MRS;
                        end else begin
                            init_ref_cnt <= init_ref_cnt + 4'd1;
                        end
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                SD_INIT_MRS: begin
                    if (sd_timer == 16'd0) begin
                        dram_cmd_q  <= CMD_MRS;
                        dram_ba_q   <= 2'b00;
                        dram_addr_q <= MODE_REG;
                    end
                    if (sd_timer == 16'd2) begin // tMRD = 3 CLK >= 2 CLK
                        init_done_sd <= 1'b1;
                        sd_timer     <= 16'd0;
                        sd_state     <= SD_IDLE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                SD_IDLE: begin
                    sd_timer <= 16'd0;
                    if (ref_debt > 3'd0) begin
                        dram_cmd_q <= CMD_REF;
                        ref_debt   <= ref_debt - 3'd1;
                        sd_state   <= SD_REFRESH;
                    end else if (cmd_pending_sd) begin
                        lat_is_bank1 <= cmd_is_bank1_sys;
                        lat_we       <= cmd_we_sys;
                        lat_addr     <= cmd_addr_sys[7:0];
                        lat_wdata    <= cmd_wdata_sys;
                        dram_cmd_q   <= CMD_ACT;
                        dram_ba_q    <= cmd_is_bank1_sys ? 2'b01 : 2'b00;
                        dram_addr_q  <= {5'd0, cmd_addr_sys[15:8]};
                        sd_state     <= SD_CMD_ACT;
                    end else if (!seek_req_sync2
                                 && !seek_ack_sd
                                 && (pf_free_sd >= 7'd8)
                                 && ({16'd0, pf_addr_sd} < MAX_WEIGHT_WORDS)) begin
                        pf_rem_words <= next_pf_burst;
                        dram_cmd_q   <= CMD_ACT;
                        dram_ba_q    <= 2'b00;
                        dram_addr_q  <= {5'd0, pf_addr_sd[15:8]};
                        sd_state     <= SD_PF_ACT;
                    end
                end

                SD_REFRESH: begin
                    // Wait 7 additional cycles (80 ns total >= tRFC 66 ns)
                    if (sd_timer == 16'd6) begin
                        sd_timer <= 16'd0;
                        sd_state <= SD_IDLE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                // -----------------------------------------------------------
                // Single BL=4 64-Bit Read / Write with Auto-Precharge
                // -----------------------------------------------------------
                SD_CMD_ACT: begin
                    // 1 NOP wait cycle gives 20 ns ACT -> RD/WR (>= tRCD 15 ns)
                    sd_timer <= 16'd0;
                    if (lat_we) begin
                        sd_state <= SD_CMD_WRITE;
                    end else begin
                        sd_state <= SD_CMD_READ;
                    end
                end

                SD_CMD_WRITE: begin
                    case (sd_timer)
                        16'd0: begin
                            dram_cmd_q    <= CMD_WRIT;
                            dram_ba_q     <= lat_is_bank1 ? 2'b01 : 2'b00;
                            // A10=1 Auto-Precharge, col={lat_addr[7:0], 2'b00}
                            dram_addr_q   <= {2'b00, 1'b1, lat_addr[7:0], 2'b00};
                            dram_dq_out_q <= lat_wdata[15:0];
                            dram_dq_oe_q  <= 1'b1;
                        end
                        16'd1: begin
                            dram_dq_out_q <= lat_wdata[31:16];
                            dram_dq_oe_q  <= 1'b1;
                        end
                        16'd2: begin
                            dram_dq_out_q <= lat_wdata[47:32];
                            dram_dq_oe_q  <= 1'b1;
                        end
                        16'd3: begin
                            dram_dq_out_q <= lat_wdata[63:48];
                            dram_dq_oe_q  <= 1'b1;
                        end
                        default: begin end
                    endcase

                    // 4 data beats + 4 recovery cycles (tWR + tRP >= 30 ns,
                    // total ACT->IDLE = 10 cycles = 100 ns >= tRC 60 ns)
                    if (sd_timer == 16'd7) begin
                        cmd_ack_tog_sd <= cmd_req_sync2;
                        sd_timer       <= 16'd0;
                        sd_state       <= SD_IDLE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                SD_CMD_READ: begin
                    if (sd_timer == 16'd0) begin
                        dram_cmd_q        <= CMD_READ;
                        dram_ba_q         <= lat_is_bank1 ? 2'b01 : 2'b00;
                        dram_addr_q       <= {2'b00, 1'b1, lat_addr[7:0], 2'b00};
                        rd_beat_cnt       <= 2'd0;
                    end
                    if (sd_timer <= 16'd3) begin
                        rd_beat_v_pipe[0] <= 1'b1;
                        rd_is_pf_pipe[0]  <= 1'b0;
                        rd_last_b_pipe[0] <= (sd_timer == 16'd3);
                    end

                    // Wait until 4th read beat has been captured into cmd_rdata_sd
                    if ({16'd0, sd_timer} == (READ_CAPTURE_LAT + 3)) begin
                        cmd_ack_tog_sd <= cmd_req_sync2;
                        sd_timer       <= 16'd0;
                        sd_state       <= SD_IDLE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                // -----------------------------------------------------------
                // Multi-Word Sequential Weight Burst Prefetch (Bank 0)
                // -----------------------------------------------------------
                SD_PF_ACT: begin
                    // 20 ns ACT -> READ (>= tRCD 15 ns)
                    pf_sub_cyc <= 2'd0;
                    rd_beat_cnt <= 2'd0;
                    sd_state   <= SD_PF_BURST;
                end

                SD_PF_BURST: begin
                    if (pf_sub_cyc == 2'd0) begin
                        dram_cmd_q  <= CMD_READ;
                        dram_ba_q   <= 2'b00;
                        dram_addr_q <= {
                            2'b00,
                            pf_should_stop, // A10=1 Auto-Precharge on final word
                            pf_addr_sd[7:0],
                            2'b00
                        };
                        if (pf_should_stop) begin
                            pf_rem_words <= 4'd1;
                        end
                    end

                    rd_beat_v_pipe[0] <= 1'b1;
                    rd_is_pf_pipe[0]  <= 1'b1;
                    rd_last_b_pipe[0] <= (pf_sub_cyc == 2'd3);

                    if (pf_sub_cyc == 2'd3) begin
                        pf_sub_cyc <= 2'd0;
                        pf_addr_sd <= pf_addr_sd + 16'd1;
                        if (pf_rem_words <= 4'd1) begin
                            sd_timer <= 16'd0;
                            sd_state <= SD_PF_DRAIN;
                        end else begin
                            pf_rem_words <= pf_rem_words - 4'd1;
                        end
                    end else begin
                        pf_sub_cyc <= pf_sub_cyc + 2'd1;
                    end
                end

                SD_PF_DRAIN: begin
                    // Wait for final pipelined read beat + tRP margin
                    if ({16'd0, sd_timer} >= READ_CAPTURE_LAT) begin
                        sd_timer <= 16'd0;
                        sd_state <= SD_IDLE;
                    end else begin
                        sd_timer <= sd_timer + 16'd1;
                    end
                end

                default: sd_state <= SD_IDLE;
            endcase
        end
    end

endmodule
