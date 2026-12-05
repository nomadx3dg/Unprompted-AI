def add(a, b):
    return a + b


def count_words(text):
    words = text.split()
    return len(words)


def largest(numbers):
    best = numbers[0]
    for number in numbers:
        if number > best:
            best = number
    return best


def is_even(number):
    return number % 2 == 0


def tambah_semua(daftar):
    total = 0
    for nilai in daftar:
        total += nilai
    return total


def reverse(text):
    return text[::-1]
