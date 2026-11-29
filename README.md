# LCA-PIO-Optimization
## 1. Giới thiệu

Project mô phỏng hai thuật toán tối ưu hóa:
- League Championship Algorithm (LCA).
- Pigeon-Inspired Optimization (PIO).

Sử dụng Particle Swarm Optimization (PSO) làm thuật toán đối chứng.

Project được thực hiện phục vụ nghiên cứu môn Trí tuệ nhân tạo, nhằm tìm hiểu nguyên lý hoạt động, khả năng tìm kiếm nghiệm tối ưu và quá trình hội tụ của các thuật toán.

## 2. Mục tiêu nghiên cứu

- Tìm hiểu cơ sở lý thuyết của thuật toán LCA và PIO.
- Xây dựng chương trình mô phỏng bằng Python.
- Kiểm thử thuật toán trên các hàm chuẩn.
- Đánh giá khả năng tìm kiếm nghiệm tối ưu.
- So sánh hiệu quả của LCA và PIO với PSO.

## 3. Các hàm kiểm thử

- Sphere
- Rosenbrock
- Rastrigin
- Ackley
- Schwefel

## 4. Tham số thực nghiệm

| Tham số | Giá trị |
|---|---:|
| Số chiều bài toán | 10 |
| Kích thước quần thể ban đầu | 20 |
| Số lần chạy độc lập | 10 |
| Số lượt đánh giá hàm mục tiêu mỗi lần chạy | 7620 |
| Số vòng lặp LCA | 380 |
| Số vòng lặp PIO | 383 |
| Số vòng lặp PSO | 380 |

Các thuật toán được so sánh với cùng ngân sách đánh giá hàm mục tiêu.

## 5. Công nghệ sử dụng

- Python 3
- NumPy
- Matplotlib

## 6. Hướng dẫn cài đặt và sử dụng

Cài đặt các thư viện cần thiết:

```bash
python -m pip install numpy matplotlib
```

Chạy mô phỏng thuật toán LCA:

```bash
python lca_demo.py
```

Chạy mô phỏng thuật toán PIO:

```bash
python pio_demo.py
```

## 7. Kết quả thực nghiệm

Các chỉ số đánh giá:

- Best: Giá trị tốt nhất.
- Median: Giá trị trung vị.
- Mean: Giá trị trung bình.
- SD: Độ lệch chuẩn.
- Worst: Giá trị kém nhất.

Sau khi chạy chương trình, các file kết quả được tạo tự động:

| File | Nội dung |
|---|---|
| lca_results.json | Kết quả thực nghiệm LCA và PSO |
| pio_results.json | Kết quả thực nghiệm PIO và PSO |
| lca_convergence.png | Biểu đồ hội tụ LCA và PSO |
| pio_convergence.png | Biểu đồ hội tụ PIO và PSO |

## 8. Tài liệu tham khảo

1. Ali Husseinzadeh Kashan (2009).
   League Championship Algorithm: A new algorithm
   for numerical function optimization.

2. Haibin Duan và Peixin Qiao (2014).
   Pigeon-inspired optimization: a new swarm
   intelligence optimizer for air robot path planning.

## 9. Lưu ý

Mã nguồn được xây dựng nhằm mục đích học tập,
nghiên cứu và mô phỏng thuật toán.

Đây không phải bản tái lập đã được xác nhận
của hai bài báo gốc. Các tham số thực nghiệm
chưa được tối ưu hóa.
