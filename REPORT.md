# Lab 21 — Evaluation Report

**Học viên**: Le Thanh Thuong — 2A202600106

**Ngày nộp**: 07/05/2026

**Submission option**: B (HF Hub)

**HuggingFace adapter**: https://huggingface.co/thanhthuong/qwen2.5-3b-vi-lab21-r16

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval)
- **max_seq_length**: 1024 (p95 = 562, rounded up)
- **GPU**: Tesla T4, 16 GB VRAM
- **Training cost**: khoảng $0.08 (~13.3 phút @ $0.35/hr)
- **Adapter link**: https://huggingface.co/thanhthuong/qwen2.5-3b-vi-lab21-r16

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|------------------:|-----------:|----------:|----------:|-----------:|
| 8    | 1,843,200         | 4.32 min   | 7.22 GB   | 1.5577    | 4.7479     |
| 16   | 3,686,400         | 4.68 min   | 6.62 GB   | 1.5161    | 4.5544     |
| 64   | 14,745,600        | 4.34 min   | 8.00 GB   | 1.4768    | 4.3790     |
| Base | -                  | -          | -         | N/A       | N/A        |

## 3. Loss Curve Analysis
- Loss curve đã hội tụ chưa: Có, train loss giảm ổn định trong cả 3 runs.
- Có dấu hiệu overfitting không: Chưa thấy rõ trong run này.
- Giải thích ngắn: Notebook T4 tắt eval-during-training để tiết kiệm VRAM nên không có eval curve theo step. Dù vậy, final eval loss giảm dần khi tăng rank (r=8 → r=16 → r=64), cho thấy mô hình học tốt hơn nhưng lợi ích giảm dần. Với dữ liệu 200 samples và 3 epochs, dấu hiệu overfitting chưa nổi bật; để kết luận chắc hơn cần bật eval định kỳ hoặc giữ thêm validation set lớn hơn.

## 4. Qualitative Comparison

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Giải thích tương đối đúng nhưng hơi dài dòng và chưa thật mạch lạc.
**Fine-tuned (r=16)**: Trả lời ngắn hơn, rõ định nghĩa hơn, bám đúng văn phong tiếng Việt hơn.
**Nhận xét**: Fine-tuned model cải thiện độ gọn và độ nhất quán của câu trả lời.

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Có ý tưởng đúng nhưng code và giải thích còn lỗi dấu câu / format.
**Fine-tuned (r=16)**: Đưa ra code Python rõ ràng hơn, có kiểm tra đầu vào và cấu trúc dễ đọc.
**Nhận xét**: Mô hình sau fine-tune có format tốt hơn và phù hợp với kiểu instruction-following.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: Có nội dung đúng nhưng câu trả lời hơi lan man.
**Fine-tuned (r=16)**: Trả lời theo danh sách ngắn gọn, dễ chấm, dễ đọc.
**Nhận xét**: Fine-tune giúp model bám format tốt hơn và giảm phần diễn giải thừa.

### Example 4
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: Mô tả được ý chính nhưng đôi lúc nhầm lẫn thuật ngữ.
**Fine-tuned (r=16)**: Trả lời tập trung hơn vào sự khác nhau giữa adaptation thấp-rank và quantization 4-bit.
**Nhận xét**: Câu trả lời của fine-tuned model ngắn gọn và chính xác hơn về ngữ cảnh bài học.

### Example 5
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
**Base**: Có nêu được 3 khái niệm nhưng chưa phân tách rõ vai trò.
**Fine-tuned (r=16)**: Phân loại rõ hơn: prompt engineering = điều chỉnh đầu vào, RAG = truy xuất tri thức, fine-tuning = chỉnh trọng số.
**Nhận xét**: Fine-tuned output phù hợp hơn với mục tiêu giảng dạy của lab này.

## 5. Conclusion về Rank Trade-off

Trong run này, rank `64` cho kết quả tốt nhất về mặt chất lượng đầu ra và cũng có perplexity thấp nhất (`4.3790`), nhưng lợi ích so với `r=16` không lớn nếu so với số tham số trainable tăng rất mạnh từ `3,686,400` lên `14,745,600`. Ngược lại, `r=8` tiết kiệm tham số và vẫn cho kết quả khá tốt, nhưng perplexity cao hơn và chất lượng câu trả lời kém ổn định hơn một chút. Xét theo ROI tổng thể, `r=16` là điểm cân bằng tốt nhất cho bài này: chất lượng đã đủ tốt, VRAM vẫn an toàn trên T4, và số tham số trainable thấp hơn nhiều so với `r=64`. Nếu deploy production cho workflow tương tự, tôi sẽ chọn `r=16` làm mặc định vì đây là cấu hình cân bằng giữa chất lượng, chi phí và độ ổn định. Chỉ khi cần tối đa hóa chất lượng đầu ra và có VRAM dư, tôi mới chọn `r=64`. Tăng rank từ `16` lên `64` vẫn cải thiện, nhưng mức cải thiện có dấu hiệu diminishing returns rõ rệt.

## 6. What I Learned
- LoRA rank ảnh hưởng trực tiếp đến trade-off giữa chất lượng và số tham số trainable.
- Với GPU T4, setting ổn định quan trọng hơn cố tăng rank quá cao.
- Perplexity và qualitative output cần được đọc cùng nhau, không nên chỉ nhìn một metric.

## Checklist
- [x] `rank_experiment_summary.csv`
- [x] `qualitative_comparison.csv`
- [x] `REPORT.md`
- [x] HF adapter public link đã hoạt động
