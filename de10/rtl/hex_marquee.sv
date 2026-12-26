// 6-character left-scrolling CW ASCII marquee for DE10-Lite active-low HEX5..0.
module hex_marquee (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       clear_pulse,
    input  logic [7:0] char_in,
    input  logic       char_valid,
    output logic [7:0] hex0,
    output logic [7:0] hex1,
    output logic [7:0] hex2,
    output logic [7:0] hex3,
    output logic [7:0] hex4,
    output logic [7:0] hex5
);
    logic [7:0] chars [0:5];

    // Normalize lowercase ASCII a..z to uppercase A..Z.
    wire [7:0] norm_ch = (char_in >= 8'h61 && char_in <= 8'h7A)
                       ? (char_in - 8'h20)
                       : char_in;
    wire is_printable = (norm_ch >= 8'h20 && norm_ch <= 8'h5F);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            chars[5] <= "D";
            chars[4] <= "E";
            chars[3] <= "1";
            chars[2] <= "0";
            chars[1] <= " ";
            chars[0] <= " ";
        end else if (clear_pulse) begin
            chars[5] <= " ";
            chars[4] <= " ";
            chars[3] <= " ";
            chars[2] <= " ";
            chars[1] <= " ";
            chars[0] <= " ";
        end else if (char_valid && is_printable) begin
            chars[5] <= chars[4];
            chars[4] <= chars[3];
            chars[3] <= chars[2];
            chars[2] <= chars[1];
            chars[1] <= chars[0];
            chars[0] <= norm_ch;
        end
    end

    // Active-high segments {DP, G, F, E, D, C, B, A}, inverted on output.
    function automatic logic [7:0] ascii_to_seg_ah(input logic [7:0] ch);
        case (ch)
            "0": ascii_to_seg_ah = 8'b0_0111111;
            "1": ascii_to_seg_ah = 8'b0_0000110;
            "2": ascii_to_seg_ah = 8'b0_1011011;
            "3": ascii_to_seg_ah = 8'b0_1001111;
            "4": ascii_to_seg_ah = 8'b0_1100110;
            "5": ascii_to_seg_ah = 8'b0_1101101;
            "6": ascii_to_seg_ah = 8'b0_1111101;
            "7": ascii_to_seg_ah = 8'b0_0000111;
            "8": ascii_to_seg_ah = 8'b0_1111111;
            "9": ascii_to_seg_ah = 8'b0_1101111;
            "A": ascii_to_seg_ah = 8'b0_1110111;
            "B": ascii_to_seg_ah = 8'b0_1111100;
            "C": ascii_to_seg_ah = 8'b0_0111001;
            "D": ascii_to_seg_ah = 8'b0_1011110;
            "E": ascii_to_seg_ah = 8'b0_1111001;
            "F": ascii_to_seg_ah = 8'b0_1110001;
            "G": ascii_to_seg_ah = 8'b0_0111101;
            "H": ascii_to_seg_ah = 8'b0_1110110;
            "I": ascii_to_seg_ah = 8'b0_0110000;
            "J": ascii_to_seg_ah = 8'b0_0011110;
            "K": ascii_to_seg_ah = 8'b0_1110101;
            "L": ascii_to_seg_ah = 8'b0_0111000;
            "M": ascii_to_seg_ah = 8'b0_0110111;
            "N": ascii_to_seg_ah = 8'b0_1010100;
            "O": ascii_to_seg_ah = 8'b0_1011100;
            "P": ascii_to_seg_ah = 8'b0_1110011;
            "Q": ascii_to_seg_ah = 8'b0_1100111;
            "R": ascii_to_seg_ah = 8'b0_1010000;
            "S": ascii_to_seg_ah = 8'b0_1101101;
            "T": ascii_to_seg_ah = 8'b0_1111000;
            "U": ascii_to_seg_ah = 8'b0_0111110;
            "V": ascii_to_seg_ah = 8'b0_0011100;
            "W": ascii_to_seg_ah = 8'b0_0101010;
            "X": ascii_to_seg_ah = 8'b0_1110110;
            "Y": ascii_to_seg_ah = 8'b0_1101110;
            "Z": ascii_to_seg_ah = 8'b0_1011011;
            "-": ascii_to_seg_ah = 8'b0_1000000;
            "=": ascii_to_seg_ah = 8'b0_1001000;
            "+": ascii_to_seg_ah = 8'b0_1000110;
            "?": ascii_to_seg_ah = 8'b1_1010011;
            "/": ascii_to_seg_ah = 8'b0_1010010;
            "<": ascii_to_seg_ah = 8'b0_0111001;
            ">": ascii_to_seg_ah = 8'b0_0001111;
            ".": ascii_to_seg_ah = 8'b1_0000000;
            ",": ascii_to_seg_ah = 8'b1_0000100;
            default: ascii_to_seg_ah = 8'b0_0000000;
        endcase
    endfunction

    assign hex0 = ~ascii_to_seg_ah(chars[0]);
    assign hex1 = ~ascii_to_seg_ah(chars[1]);
    assign hex2 = ~ascii_to_seg_ah(chars[2]);
    assign hex3 = ~ascii_to_seg_ah(chars[3]);
    assign hex4 = ~ascii_to_seg_ah(chars[4]);
    assign hex5 = ~ascii_to_seg_ah(chars[5]);

endmodule
