import re
import pandas as pd


def parse_single_timestamp(timestamp, expected_month=None):
    """
    Parse GEFCom2014 compact timestamps.

    Raw format:
        MDDYYYY H:00
        MMDDYYYY H:00

    Examples:

        112005 1:00
        -> 2005-01-12 01:00

        1012010 1:00
        -> 2010-10-01 01:00

        1102011 1:00
        -> 2011-01-10 01:00

        1212010 1:00
        -> 2010-12-01 01:00

    expected_month is used to resolve ambiguous
    compact date strings.
    """

    if pd.isna(timestamp):
        return pd.NaT

    timestamp = str(timestamp).strip()

    # ---------------------------------------------------------
    # Separate date and hour
    # ---------------------------------------------------------

    match = re.match(
        r"^(\d+)\s+(\d{1,2}):00$",
        timestamp
    )

    if not match:
        return pd.NaT

    date_part = match.group(1)
    hour = int(match.group(2))

    if len(date_part) < 6:
        return pd.NaT

    # Last four digits = year
    year = int(date_part[-4:])

    # Remaining digits = month + day
    md_part = date_part[:-4]

    # ---------------------------------------------------------
    # Validate hour
    # ---------------------------------------------------------

    if hour < 0 or hour > 23:
        return pd.NaT

    month = None
    day = None

    # ---------------------------------------------------------
    # TASK-AWARE PARSING
    # ---------------------------------------------------------

    if expected_month is not None:

        expected_month = int(expected_month)

        month_string = str(expected_month)

        # The expected month is known from the task.
        #
        # For example:
        #
        # Task 5:
        # expected_month = 1
        #
        # 1102011
        # -> remaining part after month "1" = "10"
        # -> January 10, 2011
        #
        # Task 10:
        # expected_month = 6
        #
        # 6302011
        # -> June 30, 2011

        if not md_part.startswith(month_string):
            # This can happen for the final timestamp,
            # which belongs to the next month.
            #
            # We therefore also allow the next month's
            # first day.

            next_month = (
                expected_month % 12
            ) + 1

            next_month_string = str(next_month)

            if md_part.startswith(next_month_string):

                possible_day = md_part[
                    len(next_month_string):
                ]

                if possible_day == "":
                    return pd.NaT

                try:
                    possible_day = int(possible_day)
                except ValueError:
                    return pd.NaT

                if 1 <= possible_day <= 31:

                    month = next_month
                    day = possible_day

                else:
                    return pd.NaT

            else:
                return pd.NaT

        else:

            day_string = md_part[
                len(month_string):
            ]

            if day_string == "":
                return pd.NaT

            try:
                day = int(day_string)
            except ValueError:
                return pd.NaT

            month = expected_month

    # ---------------------------------------------------------
    # Generic parsing fallback
    # ---------------------------------------------------------

    else:

        if len(md_part) == 2:

            # Example:
            # 11 -> January 1

            month = int(md_part[0])
            day = int(md_part[1])

        elif len(md_part) == 3:

            first_two = int(md_part[:2])

            if first_two in (10, 11, 12):

                month = first_two
                day = int(md_part[2:])

            else:

                month = int(md_part[0])
                day = int(md_part[1:])

        elif len(md_part) == 4:

            month = int(md_part[:2])
            day = int(md_part[2:])

        else:

            return pd.NaT

    # ---------------------------------------------------------
    # Validate date
    # ---------------------------------------------------------

    try:

        return pd.Timestamp(
            year=year,
            month=month,
            day=day,
            hour=hour
        )

    except (ValueError, TypeError):

        return pd.NaT


def parse_timestamps(series, expected_month=None):
    """
    Parse an entire pandas Series of GEFCom timestamps.
    """

    return series.apply(
        lambda x: parse_single_timestamp(
            x,
            expected_month=expected_month
        )
    )