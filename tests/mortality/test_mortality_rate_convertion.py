from deampy.models import convert_annual_mortality_rates

age_breaks = [0, 1] + list(range(5, 100, 5))

rates, probs, life_exps = convert_annual_mortality_rates(age_breaks)

print('Age   Annual rate   Prob death   Life expectancy')
for a, r, p, le in zip(age_breaks, rates, probs, life_exps):
    print('{:<5} {:.6f}      {:.6f}     {:.1f}'.format(a, r, p, le))


convert_annual_mortality_rates(
    age_breaks, csv_file_name='outputs/mortality_by_age_group.csv')