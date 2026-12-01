# Phân tích lỗi định tính (Primary model: phobert)

- Tổng số mẫu Test: **3166**
- Tổng số mẫu dự đoán sai: **184** (5.81%)
- Ứng viên câu mỉa mai (sarcasm): **36**
- Lỗi có chứa teencode / kéo dài ký tự: **0**
- Lỗi nhầm lẫn lớp Neutral: **119**
- Lỗi phát sinh khi bỏ dấu (`no_accent_flip`): **492**

## 1. Ứng viên câu mỉa mai (Sarcasm / Đảo cực tính tự tin cao)

|   id | raw_sentence                                                         | true_name   | pred_name   |   pred_conf |
|-----:|:---------------------------------------------------------------------|:------------|:------------|------------:|
| 2470 | dạy liên hệ thực tế , giảng dễ hiểu .                                | Negative    | Positive    |       0.943 |
| 2290 | giảng viên thực hành nhiều bài thực hành trực quan , giảng dễ hiểu . | Negative    | Positive    |       0.942 |
| 1527 | nghiêm khắc trong khi dạy , kiến thức chuyên ngành cao .             | Negative    | Positive    |       0.931 |
| 2770 | dạy dễ hiểu , không bị rối .                                         | Negative    | Positive    |       0.928 |
| 1363 | slide bài giảng chưa được đưa lên .                                  | Positive    | Negative    |       0.928 |
|  436 | làm bài giảng sinh động .                                            | Negative    | Positive    |       0.92  |
|  726 | em thấy thầy giảng hơi bị buồn ngủ .                                 | Positive    | Negative    |       0.91  |
|   45 | phần lớn chỉ là lý thuyết và bài tập .                               | Positive    | Negative    |       0.909 |

## 2. Mẫu lỗi chứa Teencode / Ký tự kéo dài

_Không có mẫu thuộc nhóm này._

## 3. Mẫu nhầm lẫn liên quan lớp Neutral

|   id | raw_sentence                                                | true_name   | pred_name   |   pred_conf |
|-----:|:------------------------------------------------------------|:------------|:------------|------------:|
| 1085 | sự tận tình .                                               | Neutral     | Positive    |       0.946 |
|  121 | ví dụ phù hợp với nội dung kiến thức , hướng dẫn chi tiết . | Neutral     | Positive    |       0.942 |
|  931 | nói dễ nghe .                                               | Neutral     | Positive    |       0.941 |
| 2365 | lắng nghe cách giải quyết vấn đề của sinh viên .            | Neutral     | Positive    |       0.936 |
|  971 | giáo viên truyền đạt kinh nghiệm thực tế nhiều .            | Neutral     | Positive    |       0.936 |
|  362 | cô cho em 10 điểm thực hành colonlove .                     | Neutral     | Positive    |       0.931 |
| 2744 | giảng dạy thực tế .                                         | Neutral     | Positive    |       0.926 |
|  429 | thuyết trình thường xuyên .                                 | Negative    | Neutral     |       0.919 |

## 4. Mẫu đúng khi có dấu nhưng sai khi bỏ dấu (No-Accent)

|   id | raw_sentence                | true_name   | pred_name   |   pred_conf | no_accent_pred   |
|-----:|:----------------------------|:------------|:------------|------------:|:-----------------|
| 1300 | cô dạy nhiệt huyết .        | Positive    | Positive    |       0.954 | Negative         |
| 2903 | dạy tận tâm .               | Positive    | Positive    |       0.954 | Neutral          |
| 1439 | thầy dạy nhiệt huyết .      | Positive    | Positive    |       0.954 | Negative         |
| 2117 | giáo viên rất nhiệt huyết . | Positive    | Positive    |       0.952 | Negative         |
|  831 | dễ hiểu , đúng giờ !        | Positive    | Positive    |       0.951 | Neutral          |
|    2 | cô max có tâm .             | Positive    | Positive    |       0.951 | Neutral          |
| 1407 | thầy tâm huyết .            | Positive    | Positive    |       0.95  | Negative         |
| 2424 | thầy có tâm .               | Positive    | Positive    |       0.95  | Neutral          |
