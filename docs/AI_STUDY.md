# Learning the AI behind DemandIQ

Run the complete experiment and work through these exercises before discussing the results in an interview.

1. **Supervised learning:** explain the target (future daily sales) and the inputs (calendar and past sales). Trace one example through feature_row.
2. **Random forests:** inspect how averaging many decision trees reduces variance. Compare against histogram gradient boosting, which builds trees to improve prior predictions.
3. **Time-series leakage:** explain why a random split is invalid. Run the test that mutates final test targets and observe that the model choice is unchanged.
4. **Evaluation:** calculate MAE, RMSE and WAPE by hand on a small example. Compare each validation fold, not just the best one. Explain why a seasonal baseline may outperform ML.
5. **Kaggle practice:** obtain the official Favorita train.csv and run two prespecified store/product pairs; record the date range, dataset source and all results, including weak performance.
6. **Experiment:** use a fresh validation period to compare different lag lengths or model parameters. Never tune on the already reported final test period.
7. **Business limits:** distinguish observed sales from latent demand, and forecasts from inventory policy. Explain why forecast errors may be correlated across the lead time.

The model deliberately excludes large language models: this is a predictive AI problem where numeric forecasting and honest evaluation matter more than chat generation. ReviewLens is the natural future project for text-based generative AI.

Before describing this project on a résumé, run and explain the experiment and document the specific work and results you can substantiate.
