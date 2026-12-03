import random

with open("binary_classified_data.csv", "w") as data_file:
    secret_medium_threshold = random.randint(10, 40)
    secret_large_threshold = random.randint(60, 90)
    for i in range(50_000):
        x = random.randint(0, 101)
        if x < secret_medium_threshold:
            y = 0
        elif x < secret_large_threshold:
            y = 1
        else:
            y = 2
        data_file.write(f"{x},{y}\n")