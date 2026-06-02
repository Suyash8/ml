# Experiment 2: Statistical Analysis (Part II)

## Assignment 2

**Q.** Report which modality is better among Touchpad, Leapmotion and Eye-Gaze data. Show the statistical evidence using one-way ANOVA followed by t-test.

### One-way ANOVA
1. First take the data without the outliers and click `Data -> Data Analysis`.
2. Select `Anova: Single Factor`.
3. Select the input range of the three modalities and check `Labels in First Row`, then click `OK`.
4. Then find $\eta^2 = \frac{\text{Between Groups}}{\text{Total Subject}}$ as the effect size.

We find:

$\eta^2 = 0.250078992$

$F(2,175) = 29.18$, $p < 0.05$, $\eta^2 = 0.25$

### t-test with Equal Variance
1. Click `Data -> Data Analysis`.
2. Choose `t-Test: Two-Sample Assuming Equal Variance`.
3. Fill `Variable 1 Range` and `Variable 2 Range` with `Touchpad` and `LeapM` first. Then `LeapM` and `Eye Gaze` and then `Touchpad` and `Eye Gaze`.
4. You will get three tables of `t-Test: Two-Sample Assuming Equal Variances`.
5. We notice:
   - $P(T \le t)$ one-tail -> `0.055766` for Touchpad and LeapM
   - $P(T \le t)$ one-tail -> `3.76E-07` for LeapM and EyeGaze
   - $P(T \le t)$ one-tail -> `3.73E-08` for Touchpad and EyeGaze

### Remarks
In this study, we are comparing between three different modalities, i.e. leapmotion, touchpad, and eye gaze. The mean graph shows that touchpad took least time. Then we took one-way ANOVA and found a statistically significant difference between the three modalities with $F(2,175) = 29.18$, $p < 0.05$, $\eta^2 = 0.25$. A series of paired t-tests shows that touchpad took significantly less time than eye gaze, and leapmotion showed better performance in terms of time than eye gaze.
