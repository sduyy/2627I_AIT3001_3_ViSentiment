# Phân tích lỗi định tính (Primary model: phobert)

- Tổng số mẫu Test: **3166**
- Tổng số mẫu dự đoán sai: **199** (6.29%)
- Ứng viên câu mỉa mai (sarcasm): **71**
- Lỗi có chứa teencode / kéo dài ký tự: **0**
- Lỗi nhầm lẫn lớp Neutral: **118**
- Lỗi phát sinh khi bỏ dấu (`no_accent_flip`): **0**

## 1. Ứng viên câu mỉa mai (Sarcasm / Đảo cực tính tự tin cao)

|   id | raw_sentence                                                          | true_name   | pred_name   |   pred_conf |
|-----:|:----------------------------------------------------------------------|:------------|:------------|------------:|
| 2290 | giảng viên thực hành nhiều bài thực hành trực quan , giảng dễ hiểu .  | Negative    | Positive    |       0.989 |
| 2470 | dạy liên hệ thực tế , giảng dễ hiểu .                                 | Negative    | Positive    |       0.989 |
| 1527 | nghiêm khắc trong khi dạy , kiến thức chuyên ngành cao .              | Negative    | Positive    |       0.989 |
| 2770 | dạy dễ hiểu , không bị rối .                                          | Negative    | Positive    |       0.988 |
|  436 | làm bài giảng sinh động .                                             | Negative    | Positive    |       0.986 |
|  457 | bài giảng bằng tiếng anh giúp sinh viên tiếp cận ngoại ngữ tốt hơn .  | Negative    | Positive    |       0.986 |
| 2773 | giảng viên chia thành nhiều nhóm để sinh viên thảo luận có hiệu quả . | Negative    | Positive    |       0.985 |
| 1482 | không song song với kiến thức được học ở lớp lý thuyết .              | Positive    | Negative    |       0.984 |

## 2. Mẫu lỗi chứa Teencode / Ký tự kéo dài

_Không có mẫu thuộc nhóm này._

## 3. Mẫu nhầm lẫn liên quan lớp Neutral

|   id | raw_sentence                                                                 | true_name   | pred_name   |   pred_conf |
|-----:|:-----------------------------------------------------------------------------|:------------|:------------|------------:|
| 1085 | sự tận tình .                                                                | Neutral     | Positive    |       0.989 |
|  971 | giáo viên truyền đạt kinh nghiệm thực tế nhiều .                             | Neutral     | Positive    |       0.989 |
|  121 | ví dụ phù hợp với nội dung kiến thức , hướng dẫn chi tiết .                  | Neutral     | Positive    |       0.989 |
| 1107 | thầy dạy đủ nội dung bài học .                                               | Neutral     | Positive    |       0.988 |
| 2365 | lắng nghe cách giải quyết vấn đề của sinh viên .                             | Neutral     | Positive    |       0.988 |
| 2875 | dạy kỹ các phần quan trọng .                                                 | Neutral     | Positive    |       0.988 |
| 1486 | luôn dạy đúng và đủ số tiết .                                                | Neutral     | Positive    |       0.987 |
| 1624 | giáo viên tạo nhiều cơ hội cho sinh viên được luyện nói tiếng anh trên lớp . | Neutral     | Positive    |       0.987 |

## 4. Mẫu đúng khi có dấu nhưng sai khi bỏ dấu (No-Accent)

_Không có mẫu thuộc nhóm này._
