# Diabetes Analysis

Franklin Du

# Step 1: Choosing A Dataset

## Description

DATASET: Comprehensive Diabetes Clinical Dataset(100k rows)

SOURCE: https://www.kaggle.com/datasets/priyamchoksi/100000-diabetes-clinical-dataset

DESCRIPTION: 100,000 Diabetes Dataset for Predictive Modeling and Health Analytics

This project will use this 100k diabetes dataset to analyze any possible trends between diabetes and several different variables within the dataset. The variables that will be analyzed are: where the individual lives, their race, their hypertension, possible heart disease, smoking history, bmi, and blood glucose levels. The data will first be cleaned and condensed, reducing the race columns into a singular column and dealing with any missing data. Then each variables will be compared to the diabetes column using the corresponding tests to see if there is any correlation between those variables and whether or not the individual has diabetes.

### DATA DICTIONARY:
- year: The year the data was collected
- gender: The gender of the individual
- age: The age of the individual
- location: state or region the individual resides
- race:AfricanAmerican: Binary indicator (0 or 1)
- race:Asian: Binary indicator (0 or 1)
- race:Caucasian: Binary indicator (0 or 1)
- race:Hispanic: Binary indicator (0 or 1)
- race:Other: Binary indicator (0 or 1)
- hypertension: Binary indicator (0 or 1)
- heart_disease: Binary indicator (0 or 1)
- smoking_history: The individual's smoking history (never/current/former)
- bmi: Body mass indes of the individual
- hbA1c_lev: The HbA11c (a measure of blood sugar levels over time)
- blood_glucose_level: The blood glucose level in mg/dL
- diabetes: Binary indicator (0 or 1)

### INITIAL QUALITY AUDIT:
- Rows: 64k
- Columns: 18
- Missing Data: Some rows are missing smoking history
- Data types: 13 numeric, 3 object
- Duplicates: 14 duplicates
- Outliers:
- Some outliers in BMI, hbA1c level, blood glucose level.

## Project Outline

### Interface Plan

The data will come from kaggle and analyzed using python and Jupyter notebooks.

### Data collection and Storage Plan

The notebook downloads the public Kaggle dataset, parses its CSV in memory, and caches the raw data, cleaned data, and map geometry as Parquet files in `data/`. The Parquet caches avoid repeated downloads and cleaning while reducing storage and load time.

# Step 2: Cleaning the Dataset

## Cleaning Decisions

Standardized smoking history for easier processing, and removed "no info" rows as to only use complete entries.
Added a race and diabetes label columns, race so there is only one column for the individual's race, and diabetes label for more clear reading and processing.

## Descriptive Statistics

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>diabetes_label</th>
      <th>Diabetes</th>
      <th>No diabetes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="5" valign="top">age</th>
      <th>mean</th>
      <td>61.060034</td>
      <td>44.753663</td>
    </tr>
    <tr>
      <th>median</th>
      <td>62.000000</td>
      <td>45.000000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>14.166953</td>
      <td>19.363630</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.000000</td>
      <td>0.160000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>80.000000</td>
      <td>80.000000</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">bmi</th>
      <th>mean</th>
      <td>32.216953</td>
      <td>27.956472</td>
    </tr>
    <tr>
      <th>median</th>
      <td>30.475000</td>
      <td>27.320000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>7.612955</td>
      <td>6.209844</td>
    </tr>
    <tr>
      <th>min</th>
      <td>10.980000</td>
      <td>10.080000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>88.720000</td>
      <td>91.820000</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">blood_glucose_level</th>
      <th>mean</th>
      <td>193.622197</td>
      <td>132.969632</td>
    </tr>
    <tr>
      <th>median</th>
      <td>160.000000</td>
      <td>140.000000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>58.471300</td>
      <td>34.231273</td>
    </tr>
    <tr>
      <th>min</th>
      <td>126.000000</td>
      <td>80.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>300.000000</td>
      <td>200.000000</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">hbA1c_level</th>
      <th>mean</th>
      <td>6.933366</td>
      <td>5.395430</td>
    </tr>
    <tr>
      <th>median</th>
      <td>6.600000</td>
      <td>5.800000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.077459</td>
      <td>0.972292</td>
    </tr>
    <tr>
      <th>min</th>
      <td>5.700000</td>
      <td>3.500000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>9.000000</td>
      <td>6.600000</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">year</th>
      <th>mean</th>
      <td>2018.337213</td>
      <td>2018.358153</td>
    </tr>
    <tr>
      <th>median</th>
      <td>2019.000000</td>
      <td>2019.000000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.363770</td>
      <td>1.347873</td>
    </tr>
    <tr>
      <th>min</th>
      <td>2015.000000</td>
      <td>2015.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>2022.000000</td>
      <td>2022.000000</td>
    </tr>
  </tbody>
</table>
</div>

## Inferential Analysis

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>feature</th>
      <th>test</th>
      <th>statistic</th>
      <th>p_value_bh_display</th>
      <th>significant_after_bh</th>
      <th>diabetes_mean</th>
      <th>no_diabetes_mean</th>
      <th>cramers_v</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>age</td>
      <td>Welch t-test</td>
      <td>87.102151</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>61.060034</td>
      <td>44.753663</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>bmi</td>
      <td>Welch t-test</td>
      <td>45.159752</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>32.216953</td>
      <td>27.956472</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>blood_glucose_level</td>
      <td>Welch t-test</td>
      <td>85.287974</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>193.622197</td>
      <td>132.969632</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>hbA1c_level</td>
      <td>Welch t-test</td>
      <td>114.216321</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>6.933366</td>
      <td>5.395430</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>heart_disease</td>
      <td>Chi-square</td>
      <td>1845.041197</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.169555</td>
    </tr>
    <tr>
      <th>5</th>
      <td>hypertension</td>
      <td>Chi-square</td>
      <td>2369.571303</td>
      <td>&lt;1e-300</td>
      <td>True</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.192151</td>
    </tr>
    <tr>
      <th>6</th>
      <td>smoking_history</td>
      <td>Chi-square</td>
      <td>257.220849</td>
      <td>2.2e-56</td>
      <td>True</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.063308</td>
    </tr>
    <tr>
      <th>7</th>
      <td>gender</td>
      <td>Chi-square</td>
      <td>210.042555</td>
      <td>3.37e-46</td>
      <td>True</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.057208</td>
    </tr>
    <tr>
      <th>8</th>
      <td>location</td>
      <td>Chi-square</td>
      <td>65.285055</td>
      <td>0.171</td>
      <td>False</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.031894</td>
    </tr>
    <tr>
      <th>9</th>
      <td>year</td>
      <td>Welch t-test</td>
      <td>-1.217631</td>
      <td>0.246</td>
      <td>False</td>
      <td>2018.337213</td>
      <td>2018.358153</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>10</th>
      <td>race</td>
      <td>Chi-square</td>
      <td>4.538885</td>
      <td>0.338</td>
      <td>False</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.008410</td>
    </tr>
  </tbody>
</table>
</div>

Some of the categorical variables all of the numerical variables are statistically significant, but the effect size of the categorical variables are weak, while the numerical variables has a meaningful difference between means.

# Step 3: Static Visuals

## Bar Charts

Bar charts were used for analyzing some categorical variables as it was the easiest way to see the difference in the amount of people with and without diabetes per category.

## Histograms

Histograms were used to analyze the numerical variables as it was easiest way to see the differences in mean between those with and without diabetes.

## Accessibility Check

All graphs are consistent with the coloring and also use the colorblind palette provided by Seaborn, and have clear and explicit labels on the axises.

## Bias Critique

Using raw numbers may visually exaggerate the differences between the two populations on the bar charts.

Using density rather than raw numbers for histograms may remove some context from the dataset, and the bins are defined arbitrarily which may skew the interpretation of the histograms.

# Step 4: Interactive Dashboard

## Peer Usability Feedback

This project was done alone, so critique was done alone.
Used to have only a scatterplot as the interactive visual, but scatterplots do not show density well, so other visuals should be utilized.

## What Interactives Add

The interactive dashboard helps the viewer see the correlation between age, blood glucose levels, and having diabetes, while also showing, through the filters, that the trend remains relatively the same in every group.

# Running the notebook

## Notebook Environment

The analysis notebook uses pandas, NumPy, Matplotlib, Seaborn, SciPy, PyArrow for Parquet support, and Plotly for the interactive dashboard. Install these packages in the selected notebook environment with:

```bash
python -m pip install pandas numpy matplotlib seaborn scipy pyarrow plotly
```

## Running the interactive dashboard

Open `diabetes_dataset_analysis.ipynb` in Jupyter or VS Code and run all cells.