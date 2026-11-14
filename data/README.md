# Dataset

Files: `placement_train.csv` (45,000 rows), `placement_test.csv` (5,000 rows)
Built from `raw/` by `scripts/prepare_dataset.py` (seed 42). Placed rate is about 36%.

| Column | Type / Range | Source (raw) |
|---|---|---|
| matric_percentage | 33–99 | **Synthetic** (correlated with CGPA) |
| intermediate_percentage | 33–99 | **Synthetic** (correlated with matric + CGPA) |
| degree_type | ADP / BS / Masters | Degree: B.Sc→ADP, B.Tech/BCA→BS, MCA→Masters |
| degree_percentage | 0–100 | CGPA × 10 |
| employability_test_score | 0–100 | Aptitude_Test_Score |
| internships | 0–3 | Internships |
| projects | 0–6 | Projects |
| communication_rating | 1–10 | Communication_Skills |
| technical_rating | 1–10 | Coding_Skills |
| backlogs | 0–3 | Backlogs |
| work_experience | Yes / No | **Synthetic** (more likely with more internships) |
| employability_training | Yes / No | Certifications ≥ 2 → Yes |
| placement_status | Placed / Not Placed | Placement_Status (target) |

Dropped: Student_ID, Age, Gender, Branch, Soft_Skills_Rating, Certifications.
`student_name` is not a training feature; it is only entered in the app / Excel upload.
