data = [1, 2, 3, 4]
running_sum = []
total = 0

for num in data:
    total += num
    running_sum.append(total)
print(running_sum)  # Output: [1, 3, 6, 10]