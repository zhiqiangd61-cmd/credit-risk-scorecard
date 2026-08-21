# Give Me Some Credit - EDA findings

## Dataset health

- Rows: 150,000; predictors: 10; bad rate: 6.684%.
- MonthlyIncome missing: 19.821%.
- NumberOfDependents missing: 2.616%.
- age=0 records: 1.
- 96/98 abnormal codes in each past-due field: 269.

## Modelling implications

- Preserve the raw files; remove only the row-number column during loading.
- Fit missing-value treatment on the training split only to avoid leakage.
- Treat 96/98 past-due values as a dedicated category before WOE binning.
- Do not blindly cap DebtRatio at 1; values above 1 are common and require joint interpretation with income missingness.
- Use monotonic or supervised binning next; the business buckets here are diagnostic, not final scorecard bins.
