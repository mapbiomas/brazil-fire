"""Month arithmetic. A month is a (year, month) tuple."""


def month_range(start_year, start_month, end_year, end_month):
    out = []
    for y in range(start_year, end_year + 1):
        first = start_month if y == start_year else 1
        last = end_month if y == end_year else 12
        out.extend((y, m) for m in range(first, last + 1))
    return out


def shift_month(year, month, n):
    """(year, month) moved by n months (n may be negative)."""
    total = year * 12 + (month - 1) + n
    return total // 12, total % 12 + 1


def ym(year, month):
    return f"{year}_{month:02d}"
