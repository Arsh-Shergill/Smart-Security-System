`timescale 1ns/1ps
// Single-clock, one-pixel/beat AXI4-Stream video. TUSER=SOF, TLAST=EOL.
module face_video (
    input wire clk, input wire rst_n,
    input wire [23:0] s_axis_tdata,
    input wire s_axis_tvalid, s_axis_tuser, s_axis_tlast,
    output wire s_axis_tready,
    output reg [23:0] m_axis_tdata,
    output reg m_axis_tvalid, m_axis_tuser, m_axis_tlast,
    input wire m_axis_tready
);
    // Synchronize reset release to the video processing clock.
    (* ASYNC_REG = "TRUE" *) reg [1:0] local_reset;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) local_reset<=2'b00;
        else local_reset<={local_reset[0],1'b1};
    wire running=local_reset[1];

    wire advance = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = running && advance;
    wire fire = s_axis_tvalid && s_axis_tready;

    // Learn geometry from one complete frame; never stall video for inference.
    reg sync;
    reg [12:0] x, y, observed_w;
    reg malformed;
    wire [12:0] px = s_axis_tuser ? 13'd0 : x;
    wire [12:0] py = s_axis_tuser ? 13'd0 : y;
    reg [3:0] geometry_step;
    reg [7:0] geometry_h;
    always @* begin
        geometry_step=0; geometry_h=0;
        case ({observed_w,y})
            {13'd320,13'd240}:  begin geometry_step=2;  geometry_h=120; end
            {13'd640,13'd480}:  begin geometry_step=4;  geometry_h=120; end
            {13'd800,13'd600}:  begin geometry_step=5;  geometry_h=120; end
            {13'd1280,13'd720}: begin geometry_step=8;  geometry_h=90; end
            {13'd1920,13'd1080}:begin geometry_step=12; geometry_h=90; end
            default: begin end
        endcase
    end
    wire clean_frame = sync && !malformed && x==0 && geometry_step!=0;
    reg capture;
    reg [3:0] decimation;
    reg [7:0] grid_h;
    reg scan_current;
    wire engine_busy, engine_done, result_valid;
    wire [7:0] result_x, result_y, result_size;
    wire start_capture = clean_frame && !capture && !engine_busy;
    wire capture_matches = clean_frame && geometry_step==decimation && geometry_h==grid_h;
    wire start_scan = fire && s_axis_tuser && capture && capture_matches;
    always @(posedge clk) begin
        if (!running) scan_current<=0;
        else if (start_scan) scan_current<=1;
        else if (fire && s_axis_tuser && !capture_matches) scan_current<=0;
    end

    reg [3:0] skip_x, skip_y;
    reg [7:0] sx;
    reg [14:0] row_base;
    wire [3:0] step_px = s_axis_tuser ? geometry_step : decimation;
    wire [7:0] sample_x = s_axis_tuser ? 8'd0 : sx;
    wire [14:0] sample_base = s_axis_tuser ? 15'd0 : row_base;
    wire sample = fire && (s_axis_tuser ? start_capture :
                  (capture && skip_x==0 && skip_y==0)) &&
                  sample_x<160 && sample_base<19200;
    wire [9:0] luma = {2'b0,s_axis_tdata[23:16]} +
                      {1'b0,s_axis_tdata[15:8],1'b0} +
                      {2'b0,s_axis_tdata[7:0]};
    always @(posedge clk) begin
        if (!running) begin
            sync<=0; x<=0; y<=0; observed_w<=0; malformed<=0;
            capture<=0; decimation<=0; grid_h<=0;
            skip_x<=0; skip_y<=0; sx<=0; row_base<=0;
        end else if (fire) begin
            if (s_axis_tuser) begin
                sync<=1; malformed<=0; observed_w<=s_axis_tlast ? 13'd1 : 13'd0;
                capture<=start_capture;
                if (start_capture) begin decimation<=geometry_step; grid_h<=geometry_h; end
                skip_y<=0; row_base<=0;
                skip_x<=start_capture ? geometry_step-1'b1 : 4'd0; sx<=1;
            end
            if (s_axis_tlast) begin
                x<=0;
                y<= (py==8191) ? py : py+1'b1;
                if (!s_axis_tuser) begin
                    if (y==0) observed_w<=px+1'b1;
                    else if (observed_w!=px+1'b1 || px==8191 || y==8191) malformed<=1;
                    if (capture) begin
                        skip_x<=0; sx<=0;
                        if (skip_y==0) begin
                            skip_y<=decimation-1'b1;
                            if (row_base<19200) row_base<=row_base+15'd160;
                        end else skip_y<=skip_y-1'b1;
                    end
                end
            end else begin
                x<= (px==8191) ? px : px+1'b1;
                y<=py;
                if (!s_axis_tuser && px==8191) malformed<=1;
                if (!s_axis_tuser && capture) begin
                    if (skip_x==0) begin
                        skip_x<=step_px-1'b1;
                        if (sx<160) sx<=sx+1'b1;
                    end else skip_x<=skip_x-1'b1;
                end
            end
        end
    end

    // A line accumulator + previous integral row. The full image integral
    // wraps modulo 2^18; all queried block sums (at most 24*24*255) fit.
    (* ram_style="distributed" *) reg [17:0] prev_line [0:159];
    (* ram_style="block" *) reg [17:0] integral [0:19199];
    reg pending;
    reg [7:0] sample_col, gray;
    reg [14:0] wr_addr;
    reg first_row;
    reg [17:0] row_sum, above;
    wire [17:0] next_row_sum = (sample_col==0 ? 18'd0 : row_sum) + {10'd0,gray};
    wire [17:0] next_integral = next_row_sum + (first_row ? 18'd0 : above);
    wire rd_en;
    wire [14:0] rd_a, rd_b;
    reg [17:0] q_a,q_b;
    always @(posedge clk) begin
        if (!running) begin pending<=0; row_sum<=0; end
        else begin
            pending<=sample;
            if (sample) begin
                sample_col<=sample_x; gray<=luma[9:2];
                wr_addr<=sample_base+{7'd0,sample_x};
                first_row<=sample_base==0; above<=prev_line[sample_x];
            end
            if (pending) row_sum<=next_row_sum;
        end
    end
    always @(posedge clk) begin
        if (pending) prev_line[sample_col]<=next_integral;
        if (pending) integral[wr_addr]<=next_integral;
        else if (rd_en) q_a<=integral[rd_a];
    end
    always @(posedge clk) if (rd_en) q_b<=integral[rd_b];

    face_lbp_scan scanner (
        .clk(clk),.rst_n(running),.start(start_scan),.grid_height(grid_h),
        .busy(engine_busy),.done(engine_done),.found(result_valid),
        .box_x(result_x),.box_y(result_y),.box_size(result_size),
        .rd_en(rd_en),.rd_a(rd_a),.rd_b(rd_b),.q_a(q_a),.q_b(q_b)
    );

    function [12:0] to_pixel;
        input [7:0] a;
        input [3:0] step;
        reg [12:0] n;
        begin
            n={5'd0,a};
            case(step)
                4'd2:  to_pixel=n<<1;
                4'd4:  to_pixel=n<<2;
                4'd5:  to_pixel=(n<<2)+n;
                4'd8:  to_pixel=n<<3;
                4'd12: to_pixel=(n<<3)+(n<<2);
                default: to_pixel=0;
            endcase
        end
    endfunction

    reg [12:0] pending_x0,pending_y0,pending_x1,pending_y1;
    reg [12:0] bx0, by0, bx1, by1;
    reg [3:0] result_step;
    reg [7:0] result_h;
    reg next_box, box_on;
    reg missed_scan;
    wire [8:0] result_right = {1'b0,result_x}+{1'b0,result_size};
    wire [8:0] result_bottom = {1'b0,result_y}+{1'b0,result_size};
    wire result_in_bounds = result_size!=0 && result_right<=9'd160 &&
                            result_bottom<={1'b0,grid_h};
    wire scan_complete = engine_done && scan_current;
    wire take_result = scan_complete && result_valid && result_in_bounds;
    wire clear_box = scan_complete && !take_result && missed_scan;
    wire pending_matches = result_h==geometry_h && result_step==geometry_step;
    wire [12:0] result_x0 = to_pixel(result_x,decimation);
    wire [12:0] result_y0 = to_pixel(result_y,decimation);
    wire [12:0] result_x1 = to_pixel(result_right[7:0],decimation)-1'b1;
    wire [12:0] result_y1 = to_pixel(result_bottom[7:0],decimation)-1'b1;
    // A scan can complete on the same cycle as the first pixel of a frame.
    wire show_next_box = take_result ? capture_matches :
                         (next_box && !clear_box && clean_frame && pending_matches);
    wire [12:0] frame_x0 = take_result ? result_x0 : pending_x0;
    wire [12:0] frame_y0 = take_result ? result_y0 : pending_y0;
    wire [12:0] frame_x1 = take_result ? result_x1 : pending_x1;
    wire [12:0] frame_y1 = take_result ? result_y1 : pending_y1;
    wire in_box = px>=bx0 && px<=bx1 && py>=by0 && py<=by1;
    reg [12:0] edge_l,edge_t,edge_r,edge_b;
    wire on_edge = px<=edge_l || px>=edge_r || py<=edge_t || py>=edge_b;
    wire draw_edge = s_axis_tuser ?
                     (show_next_box && frame_x0==0 && frame_y0==0) :
                     (box_on && in_box && on_edge);

    always @(posedge clk) begin
        if (!running) begin
            next_box<=0; box_on<=0; result_step<=0; result_h<=0;
            missed_scan<=0;
            pending_x0<=0; pending_y0<=0; pending_x1<=0; pending_y1<=0;
            bx0<=0; by0<=0; bx1<=0; by1<=0;
            edge_l<=0; edge_t<=0; edge_r<=0; edge_b<=0;
        end else begin
            if (scan_complete) begin
                if (take_result) begin
                    next_box<=1'b1;
                    missed_scan<=0;
                    result_step<=decimation; result_h<=grid_h;
                    pending_x0<=result_x0; pending_y0<=result_y0;
                    pending_x1<=result_x1; pending_y1<=result_y1;
                end else begin
                    // Bridge one missed scan before clearing a stale result.
                    if (clear_box) next_box<=1'b0;
                    missed_scan<=1;
                end
            end
            if (fire && s_axis_tuser) begin
                box_on<=show_next_box;
                bx0<=frame_x0; by0<=frame_y0; bx1<=frame_x1; by1<=frame_y1;
                edge_l<=frame_x0+13'd2; edge_t<=frame_y0+13'd2;
                edge_r<=frame_x1-13'd2; edge_b<=frame_y1-13'd2;
                // Discard the old box if the frame is bad or the video mode changes.
                if (!clean_frame || (take_result ? !capture_matches :
                    (result_step!=0 && !pending_matches))) begin
                    next_box<=1'b0;
                    missed_scan<=0;
                end
            end
        end
    end

    always @(posedge clk) begin
        if (!running) begin
            m_axis_tvalid<=0; m_axis_tuser<=0; m_axis_tlast<=0; m_axis_tdata<=0;
        end else if (advance) begin
            m_axis_tvalid<=s_axis_tvalid;
            if (s_axis_tvalid) begin
                m_axis_tuser<=s_axis_tuser; m_axis_tlast<=s_axis_tlast;
                m_axis_tdata<=draw_edge ? 24'h00ff00 : s_axis_tdata;
            end
        end
    end
endmodule
