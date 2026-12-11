import deampy.in_out_functions as IO
import deampy.random_variates as RVGs
from deampy.data_structure import DataFrameOfObjects, OneDimDataFrame


def convert_annual_mortality_rates(age_breaks, life_exp_at_max_age=2.2, csv_file_name=None):
    """
    Reads life_tables/annual_rates.csv (columns: Age, Rate; single years of age, last age = max_age)
    and aggregates the annual mortality rates over the age groups defined by age_breaks.
    Group i covers [age_breaks[i], age_breaks[i+1]); the last group runs to max_age (e.g., 100).
    - Group mortality rate: mean of the single-year rates in the group (constant hazards).
    - Probability of death in the group: p = 1 - exp(-sum of single-year rates).
    - Life expectancy is computed backward from max_age, assuming deaths occur mid-group:
        l_i = (1 - p_i) * (width_i + l_next) + p_i * width_i / 2,   with l_max_age = life_exp_at_max_age
    :param age_breaks: (list) strictly increasing ages, e.g. [0, 1, 5, 10, ...]; last break < max_age
    :param life_exp_at_max_age: life expectancy at the oldest age in the table (2.2 years at age 100)
    :param csv_file_name: (string) if provided, the results are saved to this csv file
                          (path may be absolute or relative; missing folders are created)
    :return: (rates, probs_death, life_expectancies), each a list with one value per age break
    """
    import math
    import os

    if any(b2 <= b1 for b1, b2 in zip(age_breaks, age_breaks[1:])):
        raise ValueError('age_breaks must be strictly increasing.')

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'life_tables', 'annual_rates.csv')
    rows = IO.read_csv_rows(file_name=path, if_ignore_first_row=True, if_convert_float=True)
    rate_by_age = {int(row[0]): row[1] for row in rows}

    max_age = max(rate_by_age)
    if age_breaks[0] < min(rate_by_age) or age_breaks[-1] >= max_age:
        raise ValueError('age_breaks must be within [{}, {}).'.format(min(rate_by_age), max_age))

    upper_bounds = list(age_breaks[1:]) + [max_age]
    rates, probs = [], []
    for lower, upper in zip(age_breaks, upper_bounds):
        cum_hazard = sum(rate_by_age[a] for a in range(int(lower), int(upper)))
        rates.append(cum_hazard / (upper - lower))
        probs.append(1 - math.exp(-cum_hazard))

    life_exps = [0] * len(age_breaks)
    next_le = life_exp_at_max_age
    for i in range(len(age_breaks) - 1, -1, -1):
        width = upper_bounds[i] - age_breaks[i]
        next_le = (1 - probs[i]) * (width + next_le) + probs[i] * width / 2
        life_exps[i] = next_le

    if csv_file_name is not None:
        out_rows = [['Age', 'Annual Mortality Rate', 'Annual Probability of Death', 'Life Expectancy']]
        for row in zip(age_breaks, rates, probs, life_exps):
            out_rows.append(list(row))
        IO.write_csv(rows=out_rows, file_name=csv_file_name)

    return rates, probs, life_exps


class MortalityModelByAgeSex:
    """
    example:
        age,   sex,      mortality rate
        0,     0,        0.1,
        0,     1,        0.11,
        5,     0,        0.2,
        5,     1,        0.21,
        10,    0,        0.3
        10,    1,        0.31

    This class assumes that the first column contains age groups and the last column contains mortality rates
    """

    def __init__(self, mortality_rates, group_mins, group_maxs, group_delta, age_min, age_delta):
        """
        :param mortality_rates: (list of list) the table above
        :param group_mins: list of minimum value of x (in example above: [0, 0])
        :param group_maxs: list of maximum value of x (in example above: [10, 1])
        :param group_delta: list of interval between break points of x
                    if set to 'int', x is treated as categorical variable
                    (in example above: [5, 'int'])
        :param age_min:
        :param age_delta:
        """

        self.df = DataFrameOfObjects(list_x_min=group_mins,
                                     list_x_max=group_maxs,
                                     list_x_delta=group_delta)

        self.ageMin = age_min

        for df_row in self.df.get_rows():
            rates = []
            for row in mortality_rates:
                if df_row[:-1] == row[1:-1]:
                    rates.append(row[-1])
            self.df.set_obj(x_value=df_row[0:-1],
                            obj=RVGs.NonHomogeneousExponential(rates=rates, delta_t=age_delta))

    def sample_time_to_death(self, group, age, rng):

        if age < self.ageMin:
            raise ValueError('Current age cannot be smaller than the minimum age.')

        return self.df.get_obj(group).sample(rng=rng, arg=age)


class MortalityModelByAge:
    """
    example:
        age,   mortality rate
        0,     0.1,
        5,     0.2,
        10,    0.3
    """

    def __init__(self, age_breaks, mortality_rates, age_delta):
        """
        :param : (list of list) the table above
        :param age_delta:
        """

        if len(age_breaks) != len(mortality_rates):
            raise ValueError('The number of age breaks should be equal to the number of mortality rates.')

        # create the list of nonhomogenous exponential distributions
        y_objects = []
        for i, v in enumerate(mortality_rates):
            if v <= 0:
                raise ValueError('All y_values (rates of exponential distributions) should be greater than 0.')
            y_objects.append(RVGs.NonHomogeneousExponential(
                rates= mortality_rates[i:]
            ))

        self.ageMin = age_breaks[0]

        self.df = OneDimDataFrame(
            y_objects=y_objects,
            x_min=self.ageMin,
            x_max=age_breaks[-1],
            x_delta=age_delta)

    def sample_time_to_death(self, current_age, rng):

        if current_age < self.ageMin:
            raise ValueError('Current age cannot be smaller than the minimum age.')

        return self.df.get_obj(current_age).sample(rng=rng)
