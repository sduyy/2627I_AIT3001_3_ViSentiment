# Phân tích lỗi định tính (Primary model: phobert)

- Tổng số mẫu Test: **3166**
- Tổng số mẫu dự đoán sai: **179** (5.65%)
- Ứng viên câu mỉa mai (sarcasm): **40**
- Lỗi có chứa teencode / kéo dài ký tự: **0**
- Lỗi nhầm lẫn lớp Neutral: **117**
- Lỗi phát sinh khi bỏ dấu (`no_accent_flip`): **418**

## 1. Ứng viên câu mỉa mai (Sarcasm / Đảo cực tính tự tin cao)

|   id | raw_sentence                                                              | true_name   | pred_name   |   pred_conf |
|-----:|:--------------------------------------------------------------------------|:------------|:------------|------------:|
| 2470 | dạy liên hệ thực tế , giảng dễ hiểu .                                     | Negative    | Positive    |       0.937 |
|  726 | em thấy thầy giảng hơi bị buồn ngủ .                                      | Positive    | Negative    |       0.933 |
| 2290 | giảng viên thực hành nhiều bài thực hành trực quan , giảng dễ hiểu .      | Negative    | Positive    |       0.931 |
|  214 | cô hoàng toàn không dùng courses hay các phương tiện liên lạc thông báo . | Positive    | Negative    |       0.924 |
| 1363 | slide bài giảng chưa được đưa lên .                                       | Positive    | Negative    |       0.922 |
| 2770 | dạy dễ hiểu , không bị rối .                                              | Negative    | Positive    |       0.921 |
|  436 | làm bài giảng sinh động .                                                 | Negative    | Positive    |       0.919 |
| 1527 | nghiêm khắc trong khi dạy , kiến thức chuyên ngành cao .                  | Negative    | Positive    |       0.917 |

## 2. Mẫu lỗi chứa Teencode / Ký tự kéo dài

_Không có mẫu thuộc nhóm này._

## 3. Mẫu nhầm lẫn liên quan lớp Neutral

|   id | raw_sentence                                                                  | true_name   | pred_name   |   pred_conf |
|-----:|:------------------------------------------------------------------------------|:------------|:------------|------------:|
|  931 | nói dễ nghe .                                                                 | Neutral     | Positive    |       0.941 |
| 2744 | giảng dạy thực tế .                                                           | Neutral     | Positive    |       0.937 |
|  121 | ví dụ phù hợp với nội dung kiến thức , hướng dẫn chi tiết .                   | Neutral     | Positive    |       0.936 |
|  362 | cô cho em 10 điểm thực hành colonlove .                                       | Neutral     | Positive    |       0.932 |
| 1085 | sự tận tình .                                                                 | Neutral     | Positive    |       0.929 |
| 2365 | lắng nghe cách giải quyết vấn đề của sinh viên .                              | Neutral     | Positive    |       0.929 |
| 3021 | đó là một động lực rất lớn để tụi em hoàn thành hết tất cả bài tập của thầy . | Neutral     | Positive    |       0.923 |
|  971 | giáo viên truyền đạt kinh nghiệm thực tế nhiều .                              | Neutral     | Positive    |       0.922 |

## 4. Mẫu đúng khi có dấu nhưng sai khi bỏ dấu (No-Accent)

|   id | raw_sentence              | true_name   | pred_name   |   pred_conf | no_accent_pred   |
|-----:|:--------------------------|:------------|:------------|------------:|:-----------------|
| 1439 | thầy dạy nhiệt huyết .    | Positive    | Positive    |       0.948 | Negative         |
|  414 | chương trình học thú vị . | Positive    | Positive    |       0.946 | Neutral          |
|  831 | dễ hiểu , đúng giờ !      | Positive    | Positive    |       0.946 | Neutral          |
| 1300 | cô dạy nhiệt huyết .      | Positive    | Positive    |       0.945 | Negative         |
| 2590 | chương trình dễ hiểu .    | Positive    | Positive    |       0.945 | Neutral          |
| 3114 | thầy tận tình .           | Positive    | Positive    |       0.945 | Negative         |
| 1717 | thầy tận tâm nhiệt tình . | Positive    | Positive    |       0.943 | Negative         |
| 2048 | cô giảng bài kỹ !         | Positive    | Positive    |       0.942 | Neutral          |
