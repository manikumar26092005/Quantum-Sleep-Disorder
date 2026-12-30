from pathlib import Path
import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand
from django.conf import settings


class Command(BaseCommand):
    help = "Generate the deterministic 400-row Sleep Health & Lifestyle POC dataset once."

    def add_arguments(self, parser):
        parser.add_argument("--force", action="store_true", help="Regenerate the dataset.")

    def handle(self, *args, **options):
        path = Path(settings.BASE_DIR) / "data" / "sleep_health_lifestyle_poc.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not options["force"]:
            self.stdout.write(self.style.SUCCESS(f"Dataset already exists: {path}"))
            return

        rng = np.random.default_rng(42)
        rows = []

        # The paper states 400 records, while its explicit labeled class counts
        # are 219 + 77 + 78 = 374. The remaining 26 records are kept as
        # unlabeled target rows in this POC, matching the common structure of
        # the referenced Sleep Health & Lifestyle dataset.
        class_specs = [
            ("None", 219),
            ("Insomnia", 77),
            ("Sleep Apnea", 78),
            ("", 26),
        ]
        occupations = [
            "Software Engineer", "Doctor", "Teacher", "Accountant",
            "Manager", "Scientist", "Nurse", "Sales Representative",
        ]

        pid = 1
        for disorder, count in class_specs:
            for _ in range(count):
                if disorder == "":
                    age = int(rng.normal(40, 10))
                    sleep_duration = float(np.clip(rng.normal(6.7, 1.0), 4.5, 9.0))
                    quality = int(np.clip(round(rng.normal(6.5, 1.5)), 1, 10))
                    activity = int(np.clip(rng.normal(55, 18), 10, 100))
                    stress = int(np.clip(round(rng.normal(5.5, 2)), 1, 10))
                    bmi = rng.choice(["Normal", "Normal Weight", "Overweight", "Obese"])
                    heart = int(np.clip(rng.normal(75, 9), 50, 110))
                    steps = int(np.clip(rng.normal(7000, 2000), 1500, 13000))
                elif disorder == "None":
                    age = int(rng.normal(35, 8))
                    sleep_duration = float(np.clip(rng.normal(7.2, 0.55), 5.8, 8.8))
                    quality = int(np.clip(round(rng.normal(8.0, 0.8)), 5, 10))
                    activity = int(np.clip(rng.normal(65, 12), 30, 95))
                    stress = int(np.clip(round(rng.normal(4.0, 1.2)), 1, 8))
                    bmi = rng.choice(["Normal", "Normal Weight", "Overweight"], p=[0.45, 0.35, 0.20])
                    heart = int(np.clip(rng.normal(70, 6), 55, 90))
                    steps = int(np.clip(rng.normal(8500, 1200), 4000, 12000))
                elif disorder == "Insomnia":
                    age = int(rng.normal(38, 9))
                    sleep_duration = float(np.clip(rng.normal(5.8, 0.5), 4.5, 7.0))
                    quality = int(np.clip(round(rng.normal(5.0, 1.0)), 2, 7))
                    activity = int(np.clip(rng.normal(45, 13), 15, 80))
                    stress = int(np.clip(round(rng.normal(7.0, 1.0)), 4, 10))
                    bmi = rng.choice(["Normal", "Overweight", "Obese"], p=[0.35, 0.45, 0.20])
                    heart = int(np.clip(rng.normal(78, 7), 60, 100))
                    steps = int(np.clip(rng.normal(6000, 1300), 2500, 10000))
                else:
                    age = int(rng.normal(47, 8))
                    sleep_duration = float(np.clip(rng.normal(6.0, 0.55), 4.8, 7.2))
                    quality = int(np.clip(round(rng.normal(5.5, 1.0)), 3, 8))
                    activity = int(np.clip(rng.normal(50, 13), 15, 85))
                    stress = int(np.clip(round(rng.normal(6.5, 1.1)), 3, 10))
                    bmi = rng.choice(["Overweight", "Obese", "Normal"], p=[0.55, 0.30, 0.15])
                    heart = int(np.clip(rng.normal(82, 7), 62, 105))
                    steps = int(np.clip(rng.normal(5600, 1400), 2000, 10000))

                gender = rng.choice(["Male", "Female"], p=[0.52, 0.48])
                occupation = rng.choice(occupations)
                systolic = int(np.clip(95 + heart * 0.72 + stress * 1.6 + rng.normal(0, 5), 100, 160))
                diastolic = int(np.clip(58 + heart * 0.25 + stress * 0.9 + rng.normal(0, 3), 60, 105))

                rows.append({
                    "Person ID": pid,
                    "Gender": gender,
                    "Age": age,
                    "Occupation": occupation,
                    "Sleep Duration": round(sleep_duration, 2),
                    "Quality of Sleep": quality,
                    "Physical Activity Level": activity,
                    "Stress Level": stress,
                    "BMI Category": bmi,
                    "Blood Pressure": f"{systolic}/{diastolic}",
                    "Heart Rate": heart,
                    "Daily Steps": steps,
                    "Sleep Disorder": disorder,
                })
                pid += 1

        df = pd.DataFrame(rows)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        df.to_csv(path, index=False)
        self.stdout.write(self.style.SUCCESS(f"Created {len(df)} rows at {path}"))
