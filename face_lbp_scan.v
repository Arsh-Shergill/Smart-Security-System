`timescale 1ns/1ps
// OpenCV MB-LBP cascade, evaluated fully in fabric. At each scan window,
// stumps read the sixteen integral corners of a 3x3 grid of equal-sized cells.
module face_lbp_scan (
    input wire clk, rst_n, start,
    input wire [7:0] grid_height,
    output wire busy,
    output reg done, found,
    output reg [7:0] box_x, box_y, box_size,
    output reg rd_en,
    output reg [14:0] rd_a, rd_b,
    input wire [17:0] q_a, q_b
);
    localparam IDLE=0, FETCH=1, GEOM=2, ISSUE=3, DRAIN=4, SUM=5,
               PATTERN=6, MASK=7, SCORE=8, NEXT=9, VOTE=10, FINISH=11,
               SUM_FINAL=12, LEAF=13, THRESHOLD=14, PLACE=15;
    localparam [3:0] LAST_SCALE=7;
    localparam [7:0] MIN_VOTES=2;
    reg [3:0] state;
    assign busy=state!=IDLE;
    reg [7:0] wx,wy,wh,limit_y;
    reg [3:0] scale;
    reg [7:0] tree;
    reg signed [21:0] subtotal;
    wire [335:0] model;
    face_lbp_model weights(.clk(clk),.en(state==FETCH),.idx(tree),.q(model));

    // The cascade was trained on 24x24 windows. Keep each 3x3 feature's
    // cells equal in area when rounding to the sampled image grid.
    function [7:0] scaled;
        input [4:0] v;
        input [3:0] s;
        reg [7:0] w, three, five;
        begin
            w={3'd0,v};
            three=w+(w<<1);
            five=w+(w<<2);
            case(s)
                0: scaled=(three+8'd2)>>2;        // 18/24
                1: scaled=w;                     // 24/24
                2: scaled=(five+8'd2)>>2;         // 30/24
                3: scaled=(three+8'd1)>>1;        // 36/24
                4: scaled=((w<<3)-w+8'd2)>>2;     // 42/24
                5: scaled=w<<1;                  // 48/24
                6: scaled=(five+8'd1)>>1;         // 60/24
                default: scaled=three;           // 72/24
            endcase
        end
    endfunction

    function [7:0] window_size;
        input [3:0] s;
        begin
            case(s)
                0: window_size=18;
                1: window_size=24;
                2: window_size=30;
                3: window_size=36;
                4: window_size=42;
                5: window_size=48;
                6: window_size=60;
                default: window_size=72;
            endcase
        end
    endfunction
    wire [7:0] next_size=window_size(scale+4'd1);
    wire [7:0] last_x=8'd160-wh;
    wire [7:0] last_y=limit_y-wh;
    wire [7:0] next_x=wx+8'd2;
    wire [7:0] next_y=wy+8'd2;

    reg [7:0] gx,gy,dx,dy,offset_x,offset_y;
    wire [7:0] max_offset_x=wh-((dx<<1)+dx);
    wire [7:0] max_offset_y=wh-((dy<<1)+dy);
    reg [2:0] pair, addr_pair, read_pair;
    reg za,zb,qa_zero,qb_zero,read_v;
    wire [7:0] col_a=gx+(pair[0] ? (dx<<1) : 8'd0);
    wire [7:0] col_b=col_a+dx;
    reg [7:0] row;
    always @* begin
        case(pair[2:1])
            0: row=gy;
            1: row=gy+dy;
            2: row=gy+(dy<<1);
            default: row=gy+(dy<<1)+dy;
        endcase
    end
    wire [14:0] prior_row={7'd0,row}-15'd1;
    wire [14:0] row_offset=(prior_row<<7)+(prior_row<<5);
    reg [17:0] corners [0:15];
    reg [17:0] cell_sum [0:8], top_diff [0:8], bottom_diff [0:8];
    integer j;
    always @(posedge clk) begin
        if(!rst_n) begin rd_en<=0; read_v<=0; end
        else begin
            rd_en<=state==ISSUE;
            if(state==ISSUE) begin
                rd_a<=(row==0 || col_a==0) ? 15'd0 : row_offset+{7'd0,col_a}-15'd1;
                rd_b<=(row==0 || col_b==0) ? 15'd0 : row_offset+{7'd0,col_b}-15'd1;
                addr_pair<=pair; za<=row==0 || col_a==0; zb<=row==0 || col_b==0;
            end
            read_v<=rd_en;
            if(rd_en) begin read_pair<=addr_pair; qa_zero<=za; qb_zero<=zb; end
            if(read_v) begin
                corners[{read_pair,1'b0}]<=qa_zero ? 18'd0 : q_a;
                corners[{read_pair,1'b1}]<=qb_zero ? 18'd0 : q_b;
            end
        end
        if(state==SUM)
            for(j=0;j<9;j=j+1) begin
                top_diff[j]<=corners[(j/3)*4+j%3]-corners[(j/3)*4+j%3+1];
                bottom_diff[j]<=corners[(j/3)*4+j%3+5]-corners[(j/3)*4+j%3+4];
            end
        if(state==SUM_FINAL)
            for(j=0;j<9;j=j+1) cell_sum[j]<=top_diff[j]+bottom_diff[j];
    end
    reg [7:0] category;
    reg [31:0] mask_word;
    reg signed [17:0] leaf;
    wire signed [17:0] selected_leaf=mask_word[category[4:0]] ?
                             $signed(model[293:276]) : $signed(model[311:294]);
    wire signed [21:0] next_score=subtotal+{{4{leaf[17]}},leaf};
    wire signed [21:0] stage_threshold=$signed(model[333:312]);

    // Group nearby, similarly sized passing windows. Keep the anchor fixed
    // so a chain of overlapping windows cannot drag a group across the image.
    reg [7:0] anchor_x [0:3], anchor_y [0:3], anchor_size [0:3];
    reg [7:0] vx [0:3], vy [0:3], vs [0:3], votes [0:3];
    reg signed [22:0] strength [0:3], best_strength;
    wire signed [22:0] margin=$signed({subtotal[21],subtotal})-
                              $signed({stage_threshold[21],stage_threshold});
    reg [7:0] best_votes;
    reg [1:0] slot;
    reg slot_match;
    integer k;
    reg [7:0] cx,cy,dist_x,dist_y,size_diff,smaller,tolerance,weakest;
    always @* begin
        cx=wx+(wh>>1); cy=wy+(wh>>1);
        slot=0; slot_match=0; weakest=votes[0];
        for(k=0;k<4;k=k+1) begin
            if (votes[k]<=weakest) begin
                slot=k[1:0]; weakest=votes[k];
            end
        end
        for(k=0;k<4;k=k+1) begin
            dist_x=(cx>anchor_x[k]) ? cx-anchor_x[k] : anchor_x[k]-cx;
            dist_y=(cy>anchor_y[k]) ? cy-anchor_y[k] : anchor_y[k]-cy;
            size_diff=(wh>anchor_size[k]) ? wh-anchor_size[k] : anchor_size[k]-wh;
            smaller=(wh<anchor_size[k]) ? wh : anchor_size[k];
            tolerance=smaller>>3;
            if (!slot_match && votes[k]!=0 && size_diff<=(smaller>>2) &&
                dist_x<=tolerance && dist_y<=tolerance) begin
                slot=k[1:0]; slot_match=1;
            end
        end
    end
    wire [7:0] updated_votes=!slot_match ? 8'd1 :
                               (votes[slot]==255 ? 8'd255 : votes[slot]+1'b1);
    wire take_window=!slot_match || margin>strength[slot];
    wire signed [22:0] updated_strength=take_window ? margin : strength[slot];

    always @(posedge clk) begin
        if (!rst_n) begin
            state<=IDLE; done<=0; found<=0; box_x<=0; box_y<=0; box_size<=0;
        end else begin
            done<=0;
            case(state)
                IDLE: if(start) begin
                    state<=grid_height>=window_size(0) && grid_height<=120 ? FETCH : FINISH;
                    wx<=0; wy<=0; scale<=0; wh<=window_size(0); limit_y<=grid_height;
                    tree<=0; subtotal<=0; best_votes<=0; best_strength<=0; found<=0;
                    votes[0]<=0; votes[1]<=0; votes[2]<=0; votes[3]<=0;
                end
                FETCH: state<=GEOM;
                GEOM: begin
                    offset_x<=scaled(model[260:256],scale);
                    offset_y<=scaled(model[265:261],scale);
                    dx<=scaled(model[270:266],scale);
                    dy<=scaled(model[275:271],scale);
                    state<=PLACE;
                end
                PLACE: begin
                    gx<=wx+(offset_x>max_offset_x ? max_offset_x : offset_x);
                    gy<=wy+(offset_y>max_offset_y ? max_offset_y : offset_y);
                    pair<=0; state<=ISSUE;
                end
                ISSUE: begin
                    pair<=pair+1'b1;
                    if(pair==7) state<=DRAIN;
                end
                DRAIN: if(read_v && read_pair==7) state<=SUM;
                SUM: state<=SUM_FINAL;
                SUM_FINAL: state<=PATTERN;
                PATTERN: begin
                    category<={cell_sum[0]>=cell_sum[4],cell_sum[1]>=cell_sum[4],
                               cell_sum[2]>=cell_sum[4],cell_sum[5]>=cell_sum[4],
                               cell_sum[8]>=cell_sum[4],cell_sum[7]>=cell_sum[4],
                               cell_sum[6]>=cell_sum[4],cell_sum[3]>=cell_sum[4]};
                    state<=MASK;
                end
                MASK: begin
                    case(category[7:5])
                        0: mask_word<=model[31:0];
                        1: mask_word<=model[63:32];
                        2: mask_word<=model[95:64];
                        3: mask_word<=model[127:96];
                        4: mask_word<=model[159:128];
                        5: mask_word<=model[191:160];
                        6: mask_word<=model[223:192];
                        default: mask_word<=model[255:224];
                    endcase
                    state<=LEAF;
                end
                LEAF: begin leaf<=selected_leaf; state<=SCORE; end
                SCORE: begin subtotal<=next_score; state<=THRESHOLD; end
                THRESHOLD: begin
                    if(model[334] && subtotal<stage_threshold) state<=NEXT;
                    else if(model[335]) state<=VOTE;
                    else begin
                        if (model[334]) subtotal<=0;
                        tree<=tree+1'b1; state<=FETCH;
                    end
                end
                VOTE: begin
                    votes[slot]<=updated_votes;
                    if (!slot_match) begin
                        anchor_x[slot]<=cx; anchor_y[slot]<=cy; anchor_size[slot]<=wh;
                    end
                    if (take_window) begin
                        vx[slot]<=wx; vy[slot]<=wy; vs[slot]<=wh;
                        strength[slot]<=margin;
                    end
                    if (updated_votes>=MIN_VOTES &&
                        (updated_votes>best_votes ||
                        (updated_votes==best_votes && updated_strength>best_strength))) begin
                        best_votes<=updated_votes; best_strength<=updated_strength; found<=1;
                        box_x<=take_window ? wx : vx[slot];
                        box_y<=take_window ? wy : vy[slot];
                        box_size<=take_window ? wh : vs[slot];
                    end
                    state<=NEXT;
                end
                NEXT: begin
                    tree<=0; subtotal<=0;
                    if (wx<last_x) begin
                        wx<=next_x>last_x ? last_x : next_x; state<=FETCH;
                    end else if (wy<last_y) begin
                        wx<=0; wy<=next_y>last_y ? last_y : next_y; state<=FETCH;
                    end else if (scale<LAST_SCALE && next_size<=limit_y) begin
                        wx<=0; wy<=0; scale<=scale+1'b1; wh<=next_size; state<=FETCH;
                    end else state<=FINISH;
                end
                FINISH: begin done<=1; state<=IDLE; end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
