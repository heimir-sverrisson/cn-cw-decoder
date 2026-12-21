// Causal 8 kHz 128-Sample Hann Window + 256-Point RFFT Passband Extractor
// (Bins 17..32 = 531.25 Hz .. 1000.0 Hz, 64-sample hop = 125.0 fps).
// Fully pipelined 4-stage streaming DFT inner loop (~2,150 cycles = 43 us
// @ 50 MHz) with registered M9K reads and registered 18x18 DSP multipliers.
module rfft256_hann (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               soft_rst,

    // Signed 16-bit 8 kHz mono PCM input stream (with backpressure)
    input  logic signed [15:0] pcm_in,
    input  logic               pcm_valid,
    output logic               pcm_ready,
    input  logic               downstream_busy,

    // 16-bin passband power stream (unsigned 52-bit = (Re>>>12)^2 + (Im>>>12)^2)
    output logic               busy,
    output logic [51:0]        pwr_val,
    output logic [3:0]         pwr_bin_idx,
    output logic               pwr_last_bin,
    output logic               pwr_valid
);
    // -----------------------------------------------------------------------
    // 1. 128-Sample PCM Circular Ring Buffer & Hann / Twiddle Synchronous ROMs
    // -----------------------------------------------------------------------
    (* ramstyle = "M9K" *)   logic signed [15:0] pcm_ring    [0:127];
    (* ramstyle = "logic" *) logic [15:0]        hann_rom    [0:127];
    (* ramstyle = "logic" *) logic [31:0]        twiddle_rom [0:255];

    initial begin
        hann_rom[  0] = 16'h0000; hann_rom[  1] = 16'h0014; hann_rom[  2] = 16'h0050; hann_rom[  3] = 16'h00B4;
        hann_rom[  4] = 16'h0140; hann_rom[  5] = 16'h01F3; hann_rom[  6] = 16'h02CD; hann_rom[  7] = 16'h03CD;
        hann_rom[  8] = 16'h04F3; hann_rom[  9] = 16'h063D; hann_rom[ 10] = 16'h07AD; hann_rom[ 11] = 16'h093F;
        hann_rom[ 12] = 16'h0AF3; hann_rom[ 13] = 16'h0CC9; hann_rom[ 14] = 16'h0EBF; hann_rom[ 15] = 16'h10D4;
        hann_rom[ 16] = 16'h1306; hann_rom[ 17] = 16'h1555; hann_rom[ 18] = 16'h17BE; hann_rom[ 19] = 16'h1A41;
        hann_rom[ 20] = 16'h1CDB; hann_rom[ 21] = 16'h1F8B; hann_rom[ 22] = 16'h2250; hann_rom[ 23] = 16'h2527;
        hann_rom[ 24] = 16'h280E; hann_rom[ 25] = 16'h2B05; hann_rom[ 26] = 16'h2E09; hann_rom[ 27] = 16'h3119;
        hann_rom[ 28] = 16'h3431; hann_rom[ 29] = 16'h3751; hann_rom[ 30] = 16'h3A77; hann_rom[ 31] = 16'h3DA0;
        hann_rom[ 32] = 16'h40CA; hann_rom[ 33] = 16'h43F4; hann_rom[ 34] = 16'h471B; hann_rom[ 35] = 16'h4A3E;
        hann_rom[ 36] = 16'h4D5B; hann_rom[ 37] = 16'h506F; hann_rom[ 38] = 16'h5379; hann_rom[ 39] = 16'h5677;
        hann_rom[ 40] = 16'h5966; hann_rom[ 41] = 16'h5C46; hann_rom[ 42] = 16'h5F14; hann_rom[ 43] = 16'h61CF;
        hann_rom[ 44] = 16'h6474; hann_rom[ 45] = 16'h6703; hann_rom[ 46] = 16'h6979; hann_rom[ 47] = 16'h6BD5;
        hann_rom[ 48] = 16'h6E15; hann_rom[ 49] = 16'h7039; hann_rom[ 50] = 16'h723F; hann_rom[ 51] = 16'h7425;
        hann_rom[ 52] = 16'h75EA; hann_rom[ 53] = 16'h778E; hann_rom[ 54] = 16'h790E; hann_rom[ 55] = 16'h7A6C;
        hann_rom[ 56] = 16'h7BA4; hann_rom[ 57] = 16'h7CB7; hann_rom[ 58] = 16'h7DA4; hann_rom[ 59] = 16'h7E6B;
        hann_rom[ 60] = 16'h7F0A; hann_rom[ 61] = 16'h7F82; hann_rom[ 62] = 16'h7FD2; hann_rom[ 63] = 16'h7FFA;
        hann_rom[ 64] = 16'h7FFA; hann_rom[ 65] = 16'h7FD2; hann_rom[ 66] = 16'h7F82; hann_rom[ 67] = 16'h7F0A;
        hann_rom[ 68] = 16'h7E6B; hann_rom[ 69] = 16'h7DA4; hann_rom[ 70] = 16'h7CB7; hann_rom[ 71] = 16'h7BA4;
        hann_rom[ 72] = 16'h7A6C; hann_rom[ 73] = 16'h790E; hann_rom[ 74] = 16'h778E; hann_rom[ 75] = 16'h75EA;
        hann_rom[ 76] = 16'h7425; hann_rom[ 77] = 16'h723F; hann_rom[ 78] = 16'h7039; hann_rom[ 79] = 16'h6E15;
        hann_rom[ 80] = 16'h6BD5; hann_rom[ 81] = 16'h6979; hann_rom[ 82] = 16'h6703; hann_rom[ 83] = 16'h6474;
        hann_rom[ 84] = 16'h61CF; hann_rom[ 85] = 16'h5F14; hann_rom[ 86] = 16'h5C46; hann_rom[ 87] = 16'h5966;
        hann_rom[ 88] = 16'h5677; hann_rom[ 89] = 16'h5379; hann_rom[ 90] = 16'h506F; hann_rom[ 91] = 16'h4D5B;
        hann_rom[ 92] = 16'h4A3E; hann_rom[ 93] = 16'h471B; hann_rom[ 94] = 16'h43F4; hann_rom[ 95] = 16'h40CA;
        hann_rom[ 96] = 16'h3DA0; hann_rom[ 97] = 16'h3A77; hann_rom[ 98] = 16'h3751; hann_rom[ 99] = 16'h3431;
        hann_rom[100] = 16'h3119; hann_rom[101] = 16'h2E09; hann_rom[102] = 16'h2B05; hann_rom[103] = 16'h280E;
        hann_rom[104] = 16'h2527; hann_rom[105] = 16'h2250; hann_rom[106] = 16'h1F8B; hann_rom[107] = 16'h1CDB;
        hann_rom[108] = 16'h1A41; hann_rom[109] = 16'h17BE; hann_rom[110] = 16'h1555; hann_rom[111] = 16'h1306;
        hann_rom[112] = 16'h10D4; hann_rom[113] = 16'h0EBF; hann_rom[114] = 16'h0CC9; hann_rom[115] = 16'h0AF3;
        hann_rom[116] = 16'h093F; hann_rom[117] = 16'h07AD; hann_rom[118] = 16'h063D; hann_rom[119] = 16'h04F3;
        hann_rom[120] = 16'h03CD; hann_rom[121] = 16'h02CD; hann_rom[122] = 16'h01F3; hann_rom[123] = 16'h0140;
        hann_rom[124] = 16'h00B4; hann_rom[125] = 16'h0050; hann_rom[126] = 16'h0014; hann_rom[127] = 16'h0000;

        twiddle_rom[  0] = 32'h7FFF0000; twiddle_rom[  1] = 32'h7FF5FCDC;
        twiddle_rom[  2] = 32'h7FD8F9B8; twiddle_rom[  3] = 32'h7FA6F696;
        twiddle_rom[  4] = 32'h7F61F374; twiddle_rom[  5] = 32'h7F09F055;
        twiddle_rom[  6] = 32'h7E9CED38; twiddle_rom[  7] = 32'h7E1DEA1E;
        twiddle_rom[  8] = 32'h7D89E707; twiddle_rom[  9] = 32'h7CE3E3F5;
        twiddle_rom[ 10] = 32'h7C29E0E6; twiddle_rom[ 11] = 32'h7B5CDDDD;
        twiddle_rom[ 12] = 32'h7A7CDAD8; twiddle_rom[ 13] = 32'h7989D7DA;
        twiddle_rom[ 14] = 32'h7884D4E1; twiddle_rom[ 15] = 32'h776BD1EF;
        twiddle_rom[ 16] = 32'h7641CF05; twiddle_rom[ 17] = 32'h7504CC21;
        twiddle_rom[ 18] = 32'h73B5C946; twiddle_rom[ 19] = 32'h7254C674;
        twiddle_rom[ 20] = 32'h70E2C3AA; twiddle_rom[ 21] = 32'h6F5EC0E9;
        twiddle_rom[ 22] = 32'h6DC9BE32; twiddle_rom[ 23] = 32'h6C23BB86;
        twiddle_rom[ 24] = 32'h6A6DB8E4; twiddle_rom[ 25] = 32'h68A6B64C;
        twiddle_rom[ 26] = 32'h66CFB3C1; twiddle_rom[ 27] = 32'h64E8B141;
        twiddle_rom[ 28] = 32'h62F1AECD; twiddle_rom[ 29] = 32'h60EBAC65;
        twiddle_rom[ 30] = 32'h5ED7AA0B; twiddle_rom[ 31] = 32'h5CB3A7BE;
        twiddle_rom[ 32] = 32'h5A82A57E; twiddle_rom[ 33] = 32'h5842A34D;
        twiddle_rom[ 34] = 32'h55F5A129; twiddle_rom[ 35] = 32'h539B9F15;
        twiddle_rom[ 36] = 32'h51339D0F; twiddle_rom[ 37] = 32'h4EBF9B18;
        twiddle_rom[ 38] = 32'h4C3F9931; twiddle_rom[ 39] = 32'h49B4975A;
        twiddle_rom[ 40] = 32'h471C9593; twiddle_rom[ 41] = 32'h447A93DD;
        twiddle_rom[ 42] = 32'h41CE9237; twiddle_rom[ 43] = 32'h3F1790A2;
        twiddle_rom[ 44] = 32'h3C568F1E; twiddle_rom[ 45] = 32'h398C8DAC;
        twiddle_rom[ 46] = 32'h36BA8C4B; twiddle_rom[ 47] = 32'h33DF8AFC;
        twiddle_rom[ 48] = 32'h30FB89BF; twiddle_rom[ 49] = 32'h2E118895;
        twiddle_rom[ 50] = 32'h2B1F877C; twiddle_rom[ 51] = 32'h28268677;
        twiddle_rom[ 52] = 32'h25288584; twiddle_rom[ 53] = 32'h222384A4;
        twiddle_rom[ 54] = 32'h1F1A83D7; twiddle_rom[ 55] = 32'h1C0B831D;
        twiddle_rom[ 56] = 32'h18F98277; twiddle_rom[ 57] = 32'h15E281E3;
        twiddle_rom[ 58] = 32'h12C88164; twiddle_rom[ 59] = 32'h0FAB80F7;
        twiddle_rom[ 60] = 32'h0C8C809F; twiddle_rom[ 61] = 32'h096A805A;
        twiddle_rom[ 62] = 32'h06488028; twiddle_rom[ 63] = 32'h0324800B;
        twiddle_rom[ 64] = 32'h00008001; twiddle_rom[ 65] = 32'hFCDC800B;
        twiddle_rom[ 66] = 32'hF9B88028; twiddle_rom[ 67] = 32'hF696805A;
        twiddle_rom[ 68] = 32'hF374809F; twiddle_rom[ 69] = 32'hF05580F7;
        twiddle_rom[ 70] = 32'hED388164; twiddle_rom[ 71] = 32'hEA1E81E3;
        twiddle_rom[ 72] = 32'hE7078277; twiddle_rom[ 73] = 32'hE3F5831D;
        twiddle_rom[ 74] = 32'hE0E683D7; twiddle_rom[ 75] = 32'hDDDD84A4;
        twiddle_rom[ 76] = 32'hDAD88584; twiddle_rom[ 77] = 32'hD7DA8677;
        twiddle_rom[ 78] = 32'hD4E1877C; twiddle_rom[ 79] = 32'hD1EF8895;
        twiddle_rom[ 80] = 32'hCF0589BF; twiddle_rom[ 81] = 32'hCC218AFC;
        twiddle_rom[ 82] = 32'hC9468C4B; twiddle_rom[ 83] = 32'hC6748DAC;
        twiddle_rom[ 84] = 32'hC3AA8F1E; twiddle_rom[ 85] = 32'hC0E990A2;
        twiddle_rom[ 86] = 32'hBE329237; twiddle_rom[ 87] = 32'hBB8693DD;
        twiddle_rom[ 88] = 32'hB8E49593; twiddle_rom[ 89] = 32'hB64C975A;
        twiddle_rom[ 90] = 32'hB3C19931; twiddle_rom[ 91] = 32'hB1419B18;
        twiddle_rom[ 92] = 32'hAECD9D0F; twiddle_rom[ 93] = 32'hAC659F15;
        twiddle_rom[ 94] = 32'hAA0BA129; twiddle_rom[ 95] = 32'hA7BEA34D;
        twiddle_rom[ 96] = 32'hA57EA57E; twiddle_rom[ 97] = 32'hA34DA7BE;
        twiddle_rom[ 98] = 32'hA129AA0B; twiddle_rom[ 99] = 32'h9F15AC65;
        twiddle_rom[100] = 32'h9D0FAECD; twiddle_rom[101] = 32'h9B18B141;
        twiddle_rom[102] = 32'h9931B3C1; twiddle_rom[103] = 32'h975AB64C;
        twiddle_rom[104] = 32'h9593B8E4; twiddle_rom[105] = 32'h93DDBB86;
        twiddle_rom[106] = 32'h9237BE32; twiddle_rom[107] = 32'h90A2C0E9;
        twiddle_rom[108] = 32'h8F1EC3AA; twiddle_rom[109] = 32'h8DACC674;
        twiddle_rom[110] = 32'h8C4BC946; twiddle_rom[111] = 32'h8AFCCC21;
        twiddle_rom[112] = 32'h89BFCF05; twiddle_rom[113] = 32'h8895D1EF;
        twiddle_rom[114] = 32'h877CD4E1; twiddle_rom[115] = 32'h8677D7DA;
        twiddle_rom[116] = 32'h8584DAD8; twiddle_rom[117] = 32'h84A4DDDD;
        twiddle_rom[118] = 32'h83D7E0E6; twiddle_rom[119] = 32'h831DE3F5;
        twiddle_rom[120] = 32'h8277E707; twiddle_rom[121] = 32'h81E3EA1E;
        twiddle_rom[122] = 32'h8164ED38; twiddle_rom[123] = 32'h80F7F055;
        twiddle_rom[124] = 32'h809FF374; twiddle_rom[125] = 32'h805AF696;
        twiddle_rom[126] = 32'h8028F9B8; twiddle_rom[127] = 32'h800BFCDC;
        twiddle_rom[128] = 32'h80010000; twiddle_rom[129] = 32'h800B0324;
        twiddle_rom[130] = 32'h80280648; twiddle_rom[131] = 32'h805A096A;
        twiddle_rom[132] = 32'h809F0C8C; twiddle_rom[133] = 32'h80F70FAB;
        twiddle_rom[134] = 32'h816412C8; twiddle_rom[135] = 32'h81E315E2;
        twiddle_rom[136] = 32'h827718F9; twiddle_rom[137] = 32'h831D1C0B;
        twiddle_rom[138] = 32'h83D71F1A; twiddle_rom[139] = 32'h84A42223;
        twiddle_rom[140] = 32'h85842528; twiddle_rom[141] = 32'h86772826;
        twiddle_rom[142] = 32'h877C2B1F; twiddle_rom[143] = 32'h88952E11;
        twiddle_rom[144] = 32'h89BF30FB; twiddle_rom[145] = 32'h8AFC33DF;
        twiddle_rom[146] = 32'h8C4B36BA; twiddle_rom[147] = 32'h8DAC398C;
        twiddle_rom[148] = 32'h8F1E3C56; twiddle_rom[149] = 32'h90A23F17;
        twiddle_rom[150] = 32'h923741CE; twiddle_rom[151] = 32'h93DD447A;
        twiddle_rom[152] = 32'h9593471C; twiddle_rom[153] = 32'h975A49B4;
        twiddle_rom[154] = 32'h99314C3F; twiddle_rom[155] = 32'h9B184EBF;
        twiddle_rom[156] = 32'h9D0F5133; twiddle_rom[157] = 32'h9F15539B;
        twiddle_rom[158] = 32'hA12955F5; twiddle_rom[159] = 32'hA34D5842;
        twiddle_rom[160] = 32'hA57E5A82; twiddle_rom[161] = 32'hA7BE5CB3;
        twiddle_rom[162] = 32'hAA0B5ED7; twiddle_rom[163] = 32'hAC6560EB;
        twiddle_rom[164] = 32'hAECD62F1; twiddle_rom[165] = 32'hB14164E8;
        twiddle_rom[166] = 32'hB3C166CF; twiddle_rom[167] = 32'hB64C68A6;
        twiddle_rom[168] = 32'hB8E46A6D; twiddle_rom[169] = 32'hBB866C23;
        twiddle_rom[170] = 32'hBE326DC9; twiddle_rom[171] = 32'hC0E96F5E;
        twiddle_rom[172] = 32'hC3AA70E2; twiddle_rom[173] = 32'hC6747254;
        twiddle_rom[174] = 32'hC94673B5; twiddle_rom[175] = 32'hCC217504;
        twiddle_rom[176] = 32'hCF057641; twiddle_rom[177] = 32'hD1EF776B;
        twiddle_rom[178] = 32'hD4E17884; twiddle_rom[179] = 32'hD7DA7989;
        twiddle_rom[180] = 32'hDAD87A7C; twiddle_rom[181] = 32'hDDDD7B5C;
        twiddle_rom[182] = 32'hE0E67C29; twiddle_rom[183] = 32'hE3F57CE3;
        twiddle_rom[184] = 32'hE7077D89; twiddle_rom[185] = 32'hEA1E7E1D;
        twiddle_rom[186] = 32'hED387E9C; twiddle_rom[187] = 32'hF0557F09;
        twiddle_rom[188] = 32'hF3747F61; twiddle_rom[189] = 32'hF6967FA6;
        twiddle_rom[190] = 32'hF9B87FD8; twiddle_rom[191] = 32'hFCDC7FF5;
        twiddle_rom[192] = 32'h00007FFF; twiddle_rom[193] = 32'h03247FF5;
        twiddle_rom[194] = 32'h06487FD8; twiddle_rom[195] = 32'h096A7FA6;
        twiddle_rom[196] = 32'h0C8C7F61; twiddle_rom[197] = 32'h0FAB7F09;
        twiddle_rom[198] = 32'h12C87E9C; twiddle_rom[199] = 32'h15E27E1D;
        twiddle_rom[200] = 32'h18F97D89; twiddle_rom[201] = 32'h1C0B7CE3;
        twiddle_rom[202] = 32'h1F1A7C29; twiddle_rom[203] = 32'h22237B5C;
        twiddle_rom[204] = 32'h25287A7C; twiddle_rom[205] = 32'h28267989;
        twiddle_rom[206] = 32'h2B1F7884; twiddle_rom[207] = 32'h2E11776B;
        twiddle_rom[208] = 32'h30FB7641; twiddle_rom[209] = 32'h33DF7504;
        twiddle_rom[210] = 32'h36BA73B5; twiddle_rom[211] = 32'h398C7254;
        twiddle_rom[212] = 32'h3C5670E2; twiddle_rom[213] = 32'h3F176F5E;
        twiddle_rom[214] = 32'h41CE6DC9; twiddle_rom[215] = 32'h447A6C23;
        twiddle_rom[216] = 32'h471C6A6D; twiddle_rom[217] = 32'h49B468A6;
        twiddle_rom[218] = 32'h4C3F66CF; twiddle_rom[219] = 32'h4EBF64E8;
        twiddle_rom[220] = 32'h513362F1; twiddle_rom[221] = 32'h539B60EB;
        twiddle_rom[222] = 32'h55F55ED7; twiddle_rom[223] = 32'h58425CB3;
        twiddle_rom[224] = 32'h5A825A82; twiddle_rom[225] = 32'h5CB35842;
        twiddle_rom[226] = 32'h5ED755F5; twiddle_rom[227] = 32'h60EB539B;
        twiddle_rom[228] = 32'h62F15133; twiddle_rom[229] = 32'h64E84EBF;
        twiddle_rom[230] = 32'h66CF4C3F; twiddle_rom[231] = 32'h68A649B4;
        twiddle_rom[232] = 32'h6A6D471C; twiddle_rom[233] = 32'h6C23447A;
        twiddle_rom[234] = 32'h6DC941CE; twiddle_rom[235] = 32'h6F5E3F17;
        twiddle_rom[236] = 32'h70E23C56; twiddle_rom[237] = 32'h7254398C;
        twiddle_rom[238] = 32'h73B536BA; twiddle_rom[239] = 32'h750433DF;
        twiddle_rom[240] = 32'h764130FB; twiddle_rom[241] = 32'h776B2E11;
        twiddle_rom[242] = 32'h78842B1F; twiddle_rom[243] = 32'h79892826;
        twiddle_rom[244] = 32'h7A7C2528; twiddle_rom[245] = 32'h7B5C2223;
        twiddle_rom[246] = 32'h7C291F1A; twiddle_rom[247] = 32'h7CE31C0B;
        twiddle_rom[248] = 32'h7D8918F9; twiddle_rom[249] = 32'h7E1D15E2;
        twiddle_rom[250] = 32'h7E9C12C8; twiddle_rom[251] = 32'h7F090FAB;
        twiddle_rom[252] = 32'h7F610C8C; twiddle_rom[253] = 32'h7FA6096A;
        twiddle_rom[254] = 32'h7FD80648; twiddle_rom[255] = 32'h7FF50324;
    end

    typedef enum logic [2:0] {
        ST_IDLE     = 3'd0,
        ST_BIN_INIT = 3'd1,
        ST_BIN_RUN  = 3'd2,
        ST_BIN_SQ   = 3'd3,
        ST_BIN_EMIT = 3'd4
    } state_t;

    state_t state;

    logic [6:0] wr_ptr;
    logic [7:0] sample_fill;
    logic [5:0] hop_cnt;
    logic [6:0] win_base;

    logic [3:0] bin_idx;
    logic [7:0] n_cnt;
    logic [7:0] tw_phase;

    wire  [5:0] k_val        = 6'd17 + {2'd0, bin_idx};
    wire        accept_pcm   = pcm_valid && pcm_ready;
    wire  [6:0] pcm_rd_addr  = win_base + n_cnt[6:0];
    wire  [6:0] hann_rd_addr = n_cnt[6:0];
    wire  [7:0] tw_rd_addr   = tw_phase;

    assign busy      = (state != ST_IDLE);
    assign pcm_ready = (state == ST_IDLE) && !downstream_busy;

    // Pure synchronous M9K RAM/ROM reads (no reset on output registers)
    logic signed [15:0] pcm_q;
    logic [15:0]        hann_q;
    logic [31:0]        tw_q;

    always_ff @(posedge clk) begin
        if (accept_pcm) begin
            pcm_ring[wr_ptr] <= pcm_in;
        end
        pcm_q  <= pcm_ring[pcm_rd_addr];
        hann_q <= hann_rom[hann_rd_addr];
        tw_q   <= twiddle_rom[tw_rd_addr];
    end

    // Registered DSP multiply & accumulate pipeline stages
    logic               v_s1;
    logic               v_s2;
    logic               v_s3;
    logic signed [31:0] win_prod_q;
    logic signed [15:0] cos_s2;
    logic signed [15:0] sin_s2;
    logic signed [33:0] re_prod_q;
    logic signed [33:0] im_prod_q;
    logic signed [39:0] re_acc;
    logic signed [39:0] im_acc;
    logic signed [25:0] re_s26;
    logic signed [25:0] im_s26;
    logic signed [51:0] re_sq_q;
    logic signed [51:0] im_sq_q;

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_rfft = &{
        1'b0,
        win_prod_q[14:0],
        re_acc[39:38],
        re_acc[11:0],
        im_acc[39:38],
        im_acc[11:0]
    };
    /* verilator lint_on UNUSEDSIGNAL */

    always_ff @(posedge clk) begin
        if (v_s1) begin
            win_prod_q <= pcm_q * $signed(hann_q);
            cos_s2     <= $signed(tw_q[31:16]);
            sin_s2     <= $signed(tw_q[15:0]);
        end
        if (v_s2) begin
            re_prod_q <= $signed(win_prod_q[31:15])
                       * $signed({cos_s2[15], cos_s2});
            im_prod_q <= $signed(win_prod_q[31:15])
                       * $signed({sin_s2[15], sin_s2});
        end
        if (state == ST_BIN_SQ) begin
            re_sq_q <= re_s26 * re_s26;
            im_sq_q <= im_s26 * im_s26;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            wr_ptr       <= 7'd0;
            sample_fill  <= 8'd0;
            hop_cnt      <= 6'd0;
            win_base     <= 7'd0;
            bin_idx      <= 4'd0;
            n_cnt        <= 8'd0;
            tw_phase     <= 8'd0;
            v_s1         <= 1'b0;
            v_s2         <= 1'b0;
            v_s3         <= 1'b0;
            re_acc       <= 40'sd0;
            im_acc       <= 40'sd0;
            re_s26       <= 26'sd0;
            im_s26       <= 26'sd0;
            pwr_val      <= 52'd0;
            pwr_bin_idx  <= 4'd0;
            pwr_last_bin <= 1'b0;
            pwr_valid    <= 1'b0;
        end else if (soft_rst) begin
            state        <= ST_IDLE;
            wr_ptr       <= 7'd0;
            sample_fill  <= 8'd0;
            hop_cnt      <= 6'd0;
            win_base     <= 7'd0;
            bin_idx      <= 4'd0;
            v_s1         <= 1'b0;
            v_s2         <= 1'b0;
            v_s3         <= 1'b0;
            pwr_last_bin <= 1'b0;
            pwr_valid    <= 1'b0;
        end else begin
            pwr_valid <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (accept_pcm) begin
                        wr_ptr <= wr_ptr + 7'd1;
                        if (sample_fill < 8'd127) begin
                            sample_fill <= sample_fill + 8'd1;
                        end else if (sample_fill == 8'd127) begin
                            sample_fill <= 8'd128;
                            hop_cnt     <= 6'd0;
                            win_base    <= wr_ptr + 7'd1;
                            bin_idx     <= 4'd0;
                            state       <= ST_BIN_INIT;
                        end else begin
                            if (hop_cnt == 6'd63) begin
                                hop_cnt  <= 6'd0;
                                win_base <= wr_ptr + 7'd1;
                                bin_idx  <= 4'd0;
                                state    <= ST_BIN_INIT;
                            end else begin
                                hop_cnt <= hop_cnt + 6'd1;
                            end
                        end
                    end
                end

                ST_BIN_INIT: begin
                    n_cnt    <= 8'd0;
                    tw_phase <= 8'd0;
                    re_acc   <= 40'sd0;
                    im_acc   <= 40'sd0;
                    v_s1     <= 1'b0;
                    v_s2     <= 1'b0;
                    v_s3     <= 1'b0;
                    state    <= ST_BIN_RUN;
                end

                ST_BIN_RUN: begin
                    if (n_cnt < 8'd128) begin
                        v_s1     <= 1'b1;
                        n_cnt    <= n_cnt + 8'd1;
                        tw_phase <= tw_phase + {2'd0, k_val};
                    end else begin
                        v_s1 <= 1'b0;
                    end
                    v_s2 <= v_s1;
                    v_s3 <= v_s2;

                    if (v_s3) begin
                        re_acc <= re_acc + {{6{re_prod_q[33]}}, re_prod_q};
                        im_acc <= im_acc + {{6{im_prod_q[33]}}, im_prod_q};
                    end

                    if (n_cnt == 8'd128 && !v_s1 && !v_s2 && !v_s3) begin
                        re_s26 <= $signed(re_acc[37:12]);
                        im_s26 <= $signed(im_acc[37:12]);
                        state  <= ST_BIN_SQ;
                    end
                end

                ST_BIN_SQ: begin
                    state <= ST_BIN_EMIT;
                end

                ST_BIN_EMIT: begin
                    pwr_val      <= re_sq_q[51:0] + im_sq_q[51:0];
                    pwr_bin_idx  <= bin_idx;
                    pwr_last_bin <= (bin_idx == 4'd15);
                    pwr_valid    <= 1'b1;
                    if (bin_idx == 4'd15) begin
                        state <= ST_IDLE;
                    end else begin
                        bin_idx <= bin_idx + 4'd1;
                        state   <= ST_BIN_INIT;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
