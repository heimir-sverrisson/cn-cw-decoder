// Avalon-MM polling wrapper for JTAG-UART (with SIMULATION bypass ports).
module jtag_uart_link (
    input  logic       clk,
    input  logic       rst_n,

    // Byte stream received from Host PC -> FPGA (with backpressure)
    output logic [7:0] rx_data,
    output logic       rx_valid,
    input  logic       rx_ready,

    // Byte stream transmitted from FPGA -> Host PC
    input  logic [7:0] tx_data,
    input  logic       tx_valid,
    output logic       tx_ready,

    // Debug: current Avalon polling state (for SW[8] LED view)
    output logic [2:0] dbg_state

`ifdef SIMULATION
    ,
    input  logic [7:0] sim_rx_data,
    input  logic       sim_rx_valid,
    output logic [7:0] sim_tx_data,
    output logic       sim_tx_valid
`endif
);

`ifdef SIMULATION
    assign rx_data      = sim_rx_data;
    assign rx_valid     = sim_rx_valid;
    assign tx_ready     = 1'b1;
    assign sim_tx_data  = tx_data;
    assign sim_tx_valid = tx_valid;
    assign dbg_state    = 3'd0;
    wire _unused_sim = &{1'b0, clk, rst_n, rx_ready};
`else
    logic        av_chipselect;
    logic        av_address;
    logic        av_read_n;
    logic [31:0] av_readdata;
    logic        av_write_n;
    logic [31:0] av_writedata;
    logic        av_waitrequest;
    logic        irq_unused;
    /* verilator lint_off UNUSEDSIGNAL */
    wire         _unused_av = &{1'b0, irq_unused, av_readdata[14:8]};
    /* verilator lint_on UNUSEDSIGNAL */

    jtag_uart u_jtag_uart (
        .clk_clk        (clk),
        .reset_reset_n  (rst_n),
        .av_chipselect  (av_chipselect),
        .av_address     (av_address),
        .av_read_n      (av_read_n),
        .av_readdata    (av_readdata),
        .av_write_n     (av_write_n),
        .av_writedata   (av_writedata),
        .av_waitrequest (av_waitrequest),
        .irq_irq        (irq_unused)
    );

    // 64-byte internal TX buffer so bursts of response text never stall RX.
    logic [7:0] tx_fifo [0:63];
    logic [5:0] tx_wr_ptr;
    logic [5:0] tx_rd_ptr;
    logic [6:0] tx_count;
    wire        tx_full  = (tx_count == 7'd64);
    wire        tx_empty = (tx_count == 7'd0);

    assign tx_ready = !tx_full;

    // A byte is available only if it is not the one being popped this
    // cycle (pop_tx is registered, so tx_count lags by one cycle).
    // Without this, the last byte of every reply was followed by a stale
    // FIFO entry (e.g. NUL), corrupting the next host line.
    wire        tx_avail = pop_tx ? (tx_count > 7'd1) : !tx_empty;

    typedef enum logic [2:0] {
        ST_POLL_RX    = 3'd0,
        ST_CHECK_WSPC = 3'd1,
        ST_WRITE_TX   = 3'd2,
        ST_IDLE_GAP   = 3'd3
    } state_t;

    state_t      state;
    logic [3:0]  poll_div;
    logic [15:0] tx_drop_timer;
    logic        pop_tx;

    assign dbg_state = state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tx_wr_ptr <= 6'd0;
            tx_rd_ptr <= 6'd0;
            tx_count  <= 7'd0;
        end else begin
            if (tx_valid && !tx_full) begin
                tx_fifo[tx_wr_ptr] <= tx_data;
                tx_wr_ptr <= tx_wr_ptr + 6'd1;
            end
            if (pop_tx && !tx_empty) begin
                tx_rd_ptr <= tx_rd_ptr + 6'd1;
            end
            case ({tx_valid && !tx_full, pop_tx && !tx_empty})
                2'b10:   tx_count <= tx_count + 7'd1;
                2'b01:   tx_count <= tx_count - 7'd1;
                default: tx_count <= tx_count;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE_GAP;
            av_chipselect  <= 1'b0;
            av_address     <= 1'b0;
            av_read_n      <= 1'b1;
            av_write_n     <= 1'b1;
            av_writedata   <= 32'd0;
            rx_data        <= 8'd0;
            rx_valid       <= 1'b0;
            poll_div       <= 4'd0;
            tx_drop_timer  <= 16'd0;
            pop_tx         <= 1'b0;
        end else begin
            rx_valid <= 1'b0;
            pop_tx   <= 1'b0;

            case (state)
                ST_IDLE_GAP: begin
                    av_chipselect <= 1'b0;
                    av_read_n     <= 1'b1;
                    av_write_n    <= 1'b1;
                    poll_div      <= poll_div + 4'd1;
                    if (tx_avail) begin
                        av_chipselect <= 1'b1;
                        av_address    <= 1'b1;
                        av_read_n     <= 1'b0;
                        state         <= ST_CHECK_WSPC;
                    end else if (rx_ready && poll_div == 4'd15) begin
                        av_chipselect <= 1'b1;
                        av_address    <= 1'b0;
                        av_read_n     <= 1'b0;
                        state         <= ST_POLL_RX;
                    end
                end

                ST_POLL_RX: begin
                    if (!av_waitrequest) begin
                        av_chipselect <= 1'b0;
                        av_read_n     <= 1'b1;
                        if (av_readdata[15]) begin
                            rx_data  <= av_readdata[7:0];
                            rx_valid <= 1'b1;
                        end
                        state <= ST_IDLE_GAP;
                    end
                end

                ST_CHECK_WSPC: begin
                    if (!av_waitrequest) begin
                        av_chipselect <= 1'b0;
                        av_read_n     <= 1'b1;
                        if (av_readdata[31:16] != 16'd0) begin
                            tx_drop_timer <= 16'd0;
                            av_chipselect <= 1'b1;
                            av_address    <= 1'b0;
                            av_write_n    <= 1'b0;
                            av_writedata  <= {24'd0, tx_fifo[tx_rd_ptr]};
                            state         <= ST_WRITE_TX;
                        end else begin
                            // Do not stall RX or standalone mode if no host PC
                            // terminal is open after ~50 ms of full TX FIFO.
                            tx_drop_timer <= tx_drop_timer + 16'd1;
                            if (tx_drop_timer == 16'hFFFF) begin
                                tx_drop_timer <= 16'd0;
                                pop_tx        <= 1'b1;
                            end
                            if (rx_ready) begin
                                av_chipselect <= 1'b1;
                                av_address    <= 1'b0;
                                av_read_n     <= 1'b0;
                                state         <= ST_POLL_RX;
                            end else begin
                                state <= ST_IDLE_GAP;
                            end
                        end
                    end
                end

                ST_WRITE_TX: begin
                    if (!av_waitrequest) begin
                        av_chipselect <= 1'b0;
                        av_write_n    <= 1'b1;
                        pop_tx        <= 1'b1;
                        // Force an RX poll after a clean 1-cycle idle bus gap.
                        poll_div      <= 4'd14;
                        state         <= ST_IDLE_GAP;
                    end
                end

                default: state <= ST_IDLE_GAP;
            endcase
        end
    end
`endif

endmodule
