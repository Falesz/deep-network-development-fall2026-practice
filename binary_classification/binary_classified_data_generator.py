import random

with open("binary_classified_data.csv", "w") as data_file:
    secret_threshold = random.randint(20, 81)
    for i in range(50_000):
        x = random.randint(0, 101)
        y = 1 if x > secret_threshold else 0
        data_file.write(f"{x},{y}\n")