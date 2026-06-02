# Experiment 1: Statistical Analysis and Reporting (Part I)

## Assignment 1

**Q.** In an experiment, we are comparing three different modalities to understand which one is better. We have selected touchpad, leapmotion and eye gaze solutions. We have collected data as it is showing. Report with statistical evidence which modality is better.

### Steps
1. We have 3 columns in the dataset namely - `Touchpad`, `LeapM` and `EyeGaze`. We first sort the 3 columns in descending order.
2. Then we find the mean of the 3 columns with the Excel formula - `=AVERAGE(A2:A58)`, `=AVERAGE(B2:B60)` and `=AVERAGE(C2:C70)` respectively.
3. Next we find the standard deviation of the 3 columns with the Excel formula - `=STDEV(start-cell, end-cell)` of the respective columns.
4. Then we find the first quartile of each of the columns with the Excel formula - `=QUARTILE(first-cell, end-cell, 1)`.
5. And also find the 3rd quartile with the help of Excel formula - `=QUARTILE(first-cell, end-cell, 3)` for each of the columns.
6. Then we find the outlier for each of the columns with the help of the formula - `=Q3 + 3*(Q3 - Q1)`.
7. Then exclude the values which were above the outlier value and create the modified dataset.
8. Again find the mean and standard deviation of the modified columns respectively with the help of formulas mentioned above.
9. Then form the bar graph with the new mean values of the 3 columns from the Insert tab.
10. Modify the title of the chart as `Comparing Mean of Different Modalities`. x-axis - `Modalities` and y-axis - `Mean Time`.
11. Select the chart elements button `+` beside the chart, go to `Error Bar` -> `More Options` -> select only positive using standard deviation values.

### Remarks
In this study, we compare between three modalities: leapmotion, touchpad, and eye gaze. The mean graph shows that touchpad took the least time. Then we used one-way ANOVA and found a statistically significant difference between the three modalities.
