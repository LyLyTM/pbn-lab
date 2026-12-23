# pbn-lab — Piecewise Bernstein activations, exact rational census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Piecewise Bernstein Networks: Scalable, Compatible and Universal Learnable
Activations* (Albool, Li, Shoukry; arXiv:2612.36615, nộp 22/12/2026).
**Chỉ đọc abstract** — lab này không tái lập benchmark ImageNet/CIFAR hay
số liệu của tác giả; mọi định nghĩa dưới đây là của lab.

## Mô hình

Một PBN vô hướng trên `[-1, 1]`: `K` đoạn, mỗi đoạn là đa thức Bernstein
bậc `d`, nối liên tục (C0) tại các knot trong. Số tham số duy nhất là
`K*d + 1` (hệ số tại knot dùng chung). Tính **exact bằng `Fraction`**:
đánh giá, đạo hàm, nhảy đạo hàm tại knot, chuyển đổi đa thức, chiếu L2
tối ưu lên không gian C0 (và C0+C1 qua hệ KKT) cho mục tiêu đa thức từng
đoạn, lỗi L2 exact. Mục tiêu siêu việt (sigmoid) và hàm Runge dùng chiếu
số + lưới float, ghi rõ là số. Thư viện chuẩn thuần.

Ba cách lấy hệ số được đối chiếu xuyên suốt:

- **Lấy mẫu** (Bernstein operator từng đoạn): hệ số = `f` tại điểm Greville.
- **Chiếu L2**: hệ số tối ưu L2 exact — oracle "huấn luyện hoàn hảo" trong
  không gian biểu diễn.
- **Hệ số exact**: chuyển đổi đa thức từng đoạn sang cơ sở Bernstein khi
  mục tiêu nằm trong không gian.

## Phát hiện chính (benchmark 8 bảng, ~16 giây)

- **Exact cần knot đúng chỗ gãy, và bậc không cứu được knot sai chỗ**:
  ReLU/LeakyReLU với knot tại 0 exact ở mọi bậc `d=1..6` ngay cả bằng lấy
  mẫu (Bernstein tái tạo hàm tuyến tính). Không có knot tại điểm gãy, chiếu
  L2 tối ưu vẫn lỗi `0,051 (d=2) → 0,011 (d=8) → 0,00061 (d=64)`. Kink tại
  `1/3`, `K=2`: knot tại 0 lỗi `0,026` (d=3), knot tại kink lỗi đúng 0;
  dời knot lệch phải tệ hơn lệch trái cùng khoảng cách (knot `2/5` cách
  `0,067` lỗi `0,0205` so knot `1/4` cách `0,083` lỗi `0,0161`) vì độ dài
  đoạn chứa kink khác nhau.
- **Biểu diễn được exact ≠ hệ số lấy mẫu exact**: sq-ReLU `max(0,x)²` với
  knot tại 0 nằm trong không gian từ `d≥2` (chiếu L2 lỗi 0), nhưng hệ số
  lấy mẫu lỗi L2 đúng `0,182574/d` (`0,0913` tại d=2, `0,0304` tại d=6) và
  tạo đạo hàm giả `1/d` tại 0 trong khi đạo hàm thật bằng 0. Tương tự
  `x⁴` một đoạn: chiếu exact từ `d≥4`, lấy mẫu lỗi `0,333` tại d=4 và chỉ
  giảm như `~1,35/d`. Khởi tạo bằng lấy mẫu để lại lỗi cấp `1/d` mà huấn
  luyện phải xoá; khẳng định "biểu diễn exact" là về không gian, không
  phải về điểm khởi tạo.
- **Chiếu thắng lấy mẫu theo cấp độ, không chỉ hằng số**: ReLU một đoạn
  (kink trong đoạn) lỗi L2 lấy mẫu giảm như `d^-3/4` (`0,158 → 0,0146`,
  d=2→64), chiếu giảm như `d^-3/2` (`0,051 → 0,00061`), tỉ lệ thắng lớn
  dần `3,1× → 24×`. Giá trị tại kink: lấy mẫu `0,25 (d=2) → 0,070 (d=32)`,
  chiếu `0,094 → 0,0095`.
- **Ngân sách 25 tham số: đoạn và bậc không thay nhau đơn điệu**. Kink
  lệch `|x−2/7|`: tốt nhất `(K=3,d=8)` lỗi `0,00170`, tệ nhất `(1,24)`
  `0,00495` và `(24,1)` `0,00492` — vị trí kink tương đối trong đoạn quan
  trọng ngang số tham số. Runge `1/(1+25x²)`: tốt nhất `(2,12)` `1,1e-4`,
  một đoạn bậc 24 chỉ `3,5e-3` (thua cả `(8,3)`). Sigmoid trơn: bậc cao
  thắng tuyệt đối, `(3,8)`/`(2,12)` đạt `~1e-11` so `(24,1)` `2,2e-5`.
  Hàm trơn muốn bậc, hàm gãy muốn knot đúng chỗ, và cả hai đều phạt cấu
  hình một đoạn bậc rất cao.
- **C1 là ràng buộc đắt đúng chỗ activation cần gãy**: ép đạo hàm liên tục
  tại knot biến ReLU exact thành lỗi `0,051 (K=2,d=2)`, `0,020 (K=2,d=3)`,
  `0,0089 (K=4,d=3)`; sq-ReLU (C1 thật) miễn phí. Với `x⁴` trơn, C1 đúng
  gấp đôi lỗi C0 tại K=2 (`0,108` so `0,054` ở d=2; `0,0135` so `0,0067`
  ở d=3). Nhảy đạo hàm của chiếu C0 cho `x⁴` bằng nhau tại mọi knot và
  đúng `32/(7K³)` — giảm 8× mỗi lần gấp đôi K. Tính liên tục C0 của PBN
  không phải thiếu sót: nó là điều kiện để chứa ReLU.
- **Hệ số Bernstein là toạ độ ổn định nhất có thể theo sup-norm**: nhiễu
  mọi hệ số `±δ` làm hàm lệch tối đa đúng `δ` (chạm tại knot, tỉ lệ trung
  bình tại trung điểm đoạn chỉ `0,46`), vì cơ sở là phân hoạch đơn vị
  không âm; cùng nhiễu trên cơ sở đơn thức bậc `d` khuếch đại tới `d+1`
  lần tại `x=1`. Giá trị hàm luôn nằm trong `[min, max]` hệ số đoạn. Nhưng
  lượng tử hoá vẫn là sàn lỗi: sigmoid fit lỗi `~1e-7` (K=4,d=3) thành
  `1,3e-3` ở 8 bit, `2,5e-4` ở 10 bit, `6,7e-5` ở 12 bit — độ chính xác
  hệ số, không phải khả năng biểu diễn, giới hạn ở cấu hình này.
- **Đơn điệu/lồi: hệ số là điều kiện đủ xa điều kiện cần**. Census 400
  vector hệ số ngẫu nhiên d=4: 24 hàm đơn điệu nhưng 17/24 có hệ số không
  đơn điệu; 31 hàm lồi nhưng 20/31 có hiệu bậc hai âm. Ép hệ số đơn điệu
  khi huấn luyện loại bỏ phần lớn hàm đơn điệu biểu diễn được.
- **Ngoại suy là nơi bậc cao trả giá**: ReLU fit một đoạn d=6 cho
  `30,0` tại x=2 và `432` tại x=3; d=12 cho `−20.330` tại x=2 và
  `−4,4 triệu` tại x=3. Có knot tại kink thì ngoại suy exact (`3` tại x=3,
  `0` tại x=−2). Sigmoid fit K=4,d=3 ngoại suy còn lành tại x=2 (`0,869`
  so `0,881`) nhưng sụp tại x=5 (`0,045` so `0,993`) và x=−5 (`0,955` so
  `0,007`) — ngoài khoảng knot, PBN là đa thức trần, cần clamp/tuyến tính
  hoá đuôi nếu đầu vào vượt khoảng huấn luyện.
- **Điều kiện Gram phạt bậc, không phạt đoạn**: số điều kiện một đoạn
  `3 (d=1) → 35 (d=3) → 2,4e4 (d=8) → 5,2e6 (d=12)`; chia đoạn giữ nguyên
  bậc 3 thì điều kiện phẳng `~51` ở K=4 và K=8, còn `(24,1)` chỉ `4,0`.
  Gradient theo tham số thưa và bị chặn: tại một điểm chỉ `d+1` trong
  `Kd+1` tham số nhận gradient, các giá trị trong `[0,1]` cộng lại bằng 1
  (K=8,d=3: 4/25 tham số, max `0,432`).

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 -m benchmarks.bench             # 8 bảng, ~16 giây
```

## Giới hạn

Chỉ activation vô hướng một chiều trên khoảng cố định; không mạng nhiều
lớp, không huấn luyện gradient thật (chiếu L2 là oracle thay thế), knot cố
định trừ bảng vị trí knot, mục tiêu sigmoid/Runge đo trên lưới float.
Chưa đọc toàn văn bài báo nên tham số hoá/knot học được của tác giả có thể
khác mô hình lab.

## English summary

Exact-rational census of piecewise Bernstein activations (inspired only by
the arXiv:2612.36615 abstract): ReLU is exact at any degree iff a knot sits
at the kink; sampling (Greville) coefficients are not the exact coefficients
for curved pieces (sq-ReLU sampling error is exactly `0.182574/d` with a
spurious derivative `1/d` at the kink); L2 projection beats sampling by a
rate (`d^-3/2` vs `d^-3/4` for a kink inside one segment); at a fixed
25-parameter budget the best segment/degree split depends on kink position
and smoothness, with one high-degree segment losing on Runge and kink
targets; C1 continuity destroys exact ReLU while costing nothing for
sq-ReLU; coefficient perturbation is sup-norm non-expansive (partition of
unity) yet 8-bit quantization floors sigmoid error at `1.3e-3`;
monotone/convex coefficient constraints exclude most monotone/convex
functions in the space; single-segment extrapolation explodes
(`-4.4e6` at x=3 for degree 12) while a knot at the kink extrapolates
exactly; Gram conditioning grows with degree (`5.2e6` at d=12) but stays
flat (`~51`) when adding segments at degree 3.
