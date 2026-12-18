def exponential_moving_average(values, beta=0.95):
    """
    Smooth a sequence using an exponential moving average.

    EMA[0] = values[0]

    EMA[k] = beta * EMA[k-1] + (1-beta) * values[k]
    """

    if len(values) == 0:
        return []

    smoothed = [values[0]]

    for value in values[1:]:
        new_value = (
            beta * smoothed[-1]
            + (1.0 - beta) * value
        )

        smoothed.append(new_value)

    return smoothed