import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import streamlit as st
import streamlit_tree_select
import warnings
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing

from scipy import stats
from scipy.stats import norm, lognorm, beta,expon, gamma, weibull_min, kstest, anderson
from streamlit_timeline import timeline
import plotly.graph_objects as go

np.seterr(divide='ignore', invalid='ignore')
warnings.filterwarnings('ignore', category=RuntimeWarning)

def check_sample_size_and_get_percentiles(data, min_size=30):
    n = len(data)
    
    if n < min_size:
        # Calculate empirical percentiles directly
        percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        empirical_values = [np.percentile(data, p * 100) for p in percentiles]
        
        return {
            'sample_size': n,
            'min_required': min_size,
            'percentiles': percentiles,
            'values': empirical_values,
            'warning': f'Sample size ({n}) is below minimum threshold ({min_size}). Only empirical percentiles are provided.',
            'modeling_allowed': False
        }
    
    return None  
def create_radar_chart(df, selected_classes=None, metrics=['R2', 'MSE', 'Mean relat diff']):
    """
    Create a radar chart comparing metrics across selected classes
    
    Parameters:
    df (DataFrame): The dataframe containing the metrics
    selected_classes (list): List of class indices to include (default: top 5 by R2)
    metrics (list): List of metrics to compare
    
    Returns:
    plotly.graph_objects.Figure: The radar chart
    """
    # If no classes specified, use top 5 by R2
    if selected_classes is None:
        selected_classes = df['R2'].sort_values(ascending=False).head(5).index.tolist()
    
    # Normalize metrics to 0-1 scale for fair comparison
    normalized_df = pd.DataFrame(index=df.index)
    
    for metric in metrics:
        if metric == 'R2':  # R2 is better when higher
            normalized_df[metric] = (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
        else:  # MSE and Mean relat diff are better when lower
            normalized_df[metric] = 1 - (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
    
    # Create radar chart
    fig = go.Figure()
    
    for class_idx in selected_classes:
        values = normalized_df.loc[class_idx, metrics].tolist()
        # Add first value again to close the loop
        values.append(values[0])
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics + [metrics[0]],  # Add first metric again to close the loop
            fill='toself',
            name=f'Class {class_idx}'
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        title="Model Performance Comparison",
        showlegend=True
    )
    
    return fig
#read data from excel file as input 
def read_excel_column(filepath, column_name_or_index, sheet_name=0):
    # Load the Excel sheet into a DataFrame
    df = pd.read_excel(filepath, sheet_name=sheet_name)

    # Get the column and name
    if isinstance(column_name_or_index, int):
        column = df.iloc[:, column_name_or_index]
        column_name = df.columns[column_name_or_index]
    else:
        column = df[column_name_or_index]
        column_name = column_name_or_index

    # Drop NaNs and convert to NumPy array
    column_data = column.dropna().to_numpy()

    return column_name, column_data
#function for class results generation
def lognormal_class_stats2(i_class_n, data, d):
    N_data = len(data)
    data_min = np.min(data)
    data_max = np.max(data)

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    lnx = np.zeros(i_class_n + 1)
    mu_lnx = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    class_rep_vals[0] = data_min + 0.9 * step
    lnx[0] = np.log(class_rep_vals[0] - d)

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        lnx[i] = np.log(class_rep_vals[i] - d)

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])

    i_vals[0] = freq[0] + 1
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    mu_lnx[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_lnx[i] = norm.ppf(fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'lnx': lnx,
        'mu_lnx': mu_lnx
    })

    model = smf.ols('mu_lnx ~ lnx', data=df.iloc[0:i_class_n]).fit()
    slope = model.params[1]
    intercept = model.params[0]
    r2 = model.rsquared

    slnx = 1 / slope
    mulnx = -intercept * slnx
    scale = np.exp(mulnx)

    p1 = lognorm.ppf(0.01, s=slnx, scale=scale)
    p50 = lognorm.ppf(0.5, s=slnx, scale=scale)
    p99 = lognorm.ppf(0.99, s=slnx, scale=scale)

    return {
        i_class_n, r2,slnx,mulnx,p1,p50, p99
    }

def lognormal_class_stats(i_class_n):
    global data, N_data, data_min, data_max, d

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    lnx = np.zeros(i_class_n + 1)
    mu_lnx = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9 #on the excel file the value is 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    lnx[0] = np.log(class_rep_vals[0] - d)

    # Frequency calculation
    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        lnx[i] = np.log(class_rep_vals[i] - d)

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])

    i_vals[0] = freq[0] 
    fi_50[0] = abs(i_vals[0] - 0.3) / (N_data + 0.4)
    mu_lnx[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n +1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_lnx[i] = norm.ppf(fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'lnx': lnx,
        'mu_lnx': mu_lnx
    })
    #print(df)
    model = smf.ols('mu_lnx ~ lnx', data=df.iloc[0:i_class_n]).fit()
    #print(f"model is : {model.rsquared}")
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2=model.rsquared

    slnx = 1 / slope
    mulnx = -intercept * slnx
    scale = np.exp(mulnx)

    p1 = lognorm.ppf(0.01, s=slnx, scale=scale)
    p50 = lognorm.ppf(0.5, s=slnx, scale=scale)
    p99 = lognorm.ppf(0.99, s=slnx, scale=scale)

    # Define percentiles to compare
    percentiles = [0.01, 0.5, 0.99]

    # Empirical percentiles (from data)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])

    # Fitted law percentiles (from lognormal)
    fitted_percentiles = lognorm.ppf(percentiles, s=slnx, scale=scale)
    relative_diff = 100*(fitted_percentiles - empirical_percentiles) / empirical_percentiles
    step_percentiles = 5
    upper_bounnd_perct= 100
    lower_bound_perct = 0
    #evaluating MSE of law_estimated vs input data array
    empirical = np.percentile(data, np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles)) #reference is the percentiles from 0 to 100 with a step of perct_step from input data array
    fitted_perc=lognorm.ppf(np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles) / 100, s=slnx, scale=scale) #estimated value at each point x corresponding to the class representative values
    mse = np.mean(( empirical- fitted_perc) ** 2)
    
    # Handle division by zero when empirical percentiles are zero
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_diff = np.where(
            empirical_percentiles != 0,
            100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
            np.where(fitted_percentiles != 0, np.inf, 0)  # If both are 0, diff is 0; if only denominator is 0, inf
        )
        
        # For mean_relat_diff, exclude zeros from denominator
        valid_mask = empirical_percentiles != 0
        if np.any(valid_mask):
            relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
            mean_relat_diff = np.mean(relative_diffs)
        else:
            # All empirical values are zero - can't compute relative difference
            mean_relat_diff = np.nan    
    #mean_relat_diff=np.mean(abs(100*(fitted_perc - empirical) / empirical))
    #print(mse)
    # Print results side-by-side
    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'slnx': slnx,
        'mulnx': mulnx,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE':mse,
        'Mean relat diff' : mean_relat_diff,
        'relative_diff': relative_diff
    }

def normal_class_stats(i_class_n):
    global data, N_data, data_min, data_max, d

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    x_vals = np.zeros(i_class_n + 1)
    mu_x = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    x_vals[0] = class_rep_vals[0] - d  # no log

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        x_vals[i] = class_rep_vals[i] - d  # no log

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])

    i_vals[0] = freq[0]
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    mu_x[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_x[i] = norm.ppf(fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'x_vals': x_vals,
        'mu_x': mu_x
    })

    model = smf.ols('mu_x ~ x_vals', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    sigma = 1 / slope
    mu = -intercept * sigma

    p1 = norm.ppf(0.01, loc=mu, scale=sigma)
    p50 = norm.ppf(0.5, loc=mu, scale=sigma)
    p99 = norm.ppf(0.99, loc=mu, scale=sigma)

    percentiles = [0.01, 0.5, 0.99]
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    fitted_percentiles = norm.ppf(percentiles, loc=mu, scale=sigma)
    relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    step_percentiles = 5
    upper_bounnd_perct = 100
    lower_bound_perct = 0

    empirical = np.percentile(data, np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles))
    fitted_perc = norm.ppf(np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles) / 100, loc=mu, scale=sigma)

    mse = np.mean((empirical - fitted_perc) ** 2)
    mean_relat_diff = np.mean(abs(100 * (fitted_perc - empirical) / empirical))

    print(mse)

    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'sigma': sigma,
        'mu': mu,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def beta_class_stats(i_class_n):
    global data, N_data, data_min, data_max

    # Normalize data to [0,1]
    scaled_data = (data - data_min) / (data_max - data_min)
    step = 1 / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    x_beta = np.zeros(i_class_n + 1)
    mu_beta = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = val0_weight * step
    x_beta[0] = class_rep_vals[0]

    def safe_minmax_scale(data, epsilon=1e-6):
        data = np.asarray(data)
        min_val = np.min(data)
        max_val = np.max(data)
        scaled = (data - min_val) / (max_val - min_val)
        # ensure values are within (0, 1) strictly
        scaled = np.clip(scaled, epsilon, 1 - epsilon)
        return scaled, min_val, max_val
    
    scaled_data, data_min, data_max = safe_minmax_scale(data)

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        x_beta[i] = class_rep_vals[i]

    freq, _ = np.histogram(scaled_data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])
    i_vals[0] = freq[0]
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    mu_beta[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_beta[i] = norm.ppf(fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'x_beta': x_beta,
        'mu_beta': mu_beta
    })

    model = smf.ols('mu_beta ~ x_beta', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    # Rough estimation of alpha and beta (not analytically perfect)
    alpha = (slope + intercept) ** 2
    beta_param = alpha / slope if slope != 0 else np.nan

    # Use scipy to refine with MLE
    from scipy.stats import beta

    
    a_mle, b_mle, loc, scale = beta.fit(scaled_data, floc=0, fscale=1)

    # Rescale percentiles back to original data space
    percentiles = [0.01, 0.5, 0.99]
    fitted_percentiles_scaled = beta.ppf(percentiles, a=a_mle, b=b_mle, loc=loc, scale=scale)
    fitted_percentiles = data_min + fitted_percentiles_scaled * (data_max - data_min)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    # MSE comparison over empirical vs fitted percentiles
    percent_range = np.arange(0, 100, 5)
    empirical = np.percentile(data, percent_range)
    fitted_scaled = beta.ppf(percent_range / 100, a=a_mle, b=b_mle, loc=loc, scale=scale)
    fitted = data_min + fitted_scaled * (data_max - data_min)

    mse = np.mean((empirical - fitted) ** 2)
    mean_relat_diff = np.mean(abs(100 * (fitted - empirical) / empirical))

    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'alpha': a_mle,
        'beta': b_mle,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def weibull_class_stats(i_class_n):
    global data, N_data, data_min, data_max

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    ln_x = np.zeros(i_class_n + 1)
    ln_ln_term = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    ln_x[0] = np.log(class_rep_vals[0])

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        ln_x[i] = np.log(class_rep_vals[i])

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])
    i_vals[0] = freq[0]
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    ln_ln_term[0] = np.log(-np.log(1 - fi_50[0]))

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        ln_ln_term[i] = np.log(-np.log(1 - fi_50[i]))

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'ln_x': ln_x,
        'ln_ln_term': ln_ln_term
    })

    model = smf.ols('ln_ln_term ~ ln_x', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    beta_shape = slope
    lambda_scale = np.exp(-intercept / slope)

    # Percentile estimates
    percentiles = [0.01, 0.5, 0.99]
    fitted_percentiles = weibull_min.ppf(percentiles, c=beta_shape, scale=lambda_scale)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    # Full curve comparison
    percent_range = np.arange(0, 100, 5)
    empirical = np.percentile(data, percent_range)
    fitted = weibull_min.ppf(percent_range / 100, c=beta_shape, scale=lambda_scale)

    mse = np.mean((empirical - fitted) ** 2)
    mean_relat_diff = np.mean(abs(100 * (fitted - empirical) / empirical))

    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'beta_shape': beta_shape,
        'lambda_scale': lambda_scale,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def gamma_class_stats(i_class_n):
    global data, N_data, data_min, data_max

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    ln_x = np.zeros(i_class_n + 1)
    z_score = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    ln_x[0] = np.log(class_rep_vals[0])

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        ln_x[i] = np.log(class_rep_vals[i])

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])
    i_vals[0] = freq[0]
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    z_score[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        z_score[i] = norm.ppf(fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'ln_x': ln_x,
        'z_score': z_score
    })

    model = smf.ols('z_score ~ ln_x', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    k_shape = (1 / slope) ** 2
    theta_scale = np.exp(-intercept * slope)

    # Percentile estimates
    percentiles = [0.01, 0.5, 0.99]
    fitted_percentiles = gamma.ppf(percentiles, a=k_shape, scale=theta_scale)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    # Full curve comparison
    percent_range = np.arange(0, 100, 5)
    empirical = np.percentile(data, percent_range)
    fitted = gamma.ppf(percent_range / 100, a=k_shape, scale=theta_scale)

    mse = np.mean((empirical - fitted) ** 2)
    mean_relat_diff = np.mean(abs(100 * (fitted - empirical) / empirical))

    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'k_shape': k_shape,
        'theta_scale': theta_scale,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def exponential_class_stats(i_class_n):
    global data, N_data, data_min, data_max, d

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    exp_x = np.zeros(i_class_n + 1)
    mu_exp_x = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    exp_x[0] = class_rep_vals[0] - d

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        exp_x[i] = class_rep_vals[i] - d

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])

    i_vals[0] = freq[0]
    fi_50[0] = (i_vals[0] - 0.3) / (N_data + 0.4)
    mu_exp_x[0] = -np.log(1 - fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_exp_x[i] = -np.log(1 - fi_50[i])

    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'x': exp_x,
        'mu_x': mu_exp_x
    })

    model = smf.ols('mu_x ~ x', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    lambda_inv = 1 / slope  # scale parameter
    p1 = expon.ppf(0.01, scale=lambda_inv)
    p50 = expon.ppf(0.5, scale=lambda_inv)
    p99 = expon.ppf(0.99, scale=lambda_inv)

    percentiles = [0.01, 0.5, 0.99]
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    fitted_percentiles = expon.ppf(percentiles, scale=lambda_inv)
    relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    step_percentiles = 5
    empirical = np.percentile(data, np.arange(0, 100, step_percentiles))
    fitted_perc = expon.ppf(np.arange(0, 100, step_percentiles) / 100, scale=lambda_inv)
    mse = np.mean((empirical - fitted_perc) ** 2)
    mean_relat_diff = np.mean(abs(100 * (fitted_perc - empirical) / empirical))

    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'lambda_inv': lambda_inv,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# Thread-safe version that doesn't use global variables
def lognormal_class_stats_thread_safe(i_class_n, data, d):
    """
    Thread-safe version of lognormal_class_stats
    """
    N_data = len(data)
    data_min = np.min(data)
    data_max = np.max(data)

    step = (data_max - data_min) / (i_class_n - 0.2)
    class_rep_vals = np.zeros(i_class_n + 1)
    lnx = np.zeros(i_class_n + 1)
    mu_lnx = np.zeros(i_class_n + 1)
    fi_50 = np.zeros(i_class_n + 1)
    i_vals = np.zeros(i_class_n + 1)

    val0_weight = 0.9
    class_rep_vals[0] = data_min + val0_weight * step
    lnx[0] = np.log(class_rep_vals[0] - d)

    for i in range(1, i_class_n + 1):
        class_rep_vals[i] = class_rep_vals[i - 1] + step
        lnx[i] = np.log(class_rep_vals[i] - d)

    freq, _ = np.histogram(data, bins=[-np.inf] + class_rep_vals.tolist()[0:i_class_n] + [np.inf])

    i_vals[0] = freq[0]
    fi_50[0] = abs(i_vals[0] - 0.3) / (N_data + 0.4) ###################here
    mu_lnx[0] = norm.ppf(fi_50[0])

    for i in range(1, i_class_n + 1):
        i_vals[i] = freq[i] + i_vals[i - 1]
        fi_50[i] = (i_vals[i] - 0.3) / (N_data + 0.4)
        mu_lnx[i] = norm.ppf(fi_50[i])
    
    df = pd.DataFrame({
        'Classes': class_rep_vals,
        'Freq_absol': freq,
        'i': i_vals,
        'Fi_50pct': fi_50,
        'lnx': lnx,
        'mu_lnx': mu_lnx
    })

    model = smf.ols('mu_lnx ~ lnx', data=df.iloc[0:i_class_n]).fit()
    slope = model.params.iloc[1]
    intercept = model.params.iloc[0]
    r2 = model.rsquared

    slnx = 1 / slope
    mulnx = -intercept * slnx
    scale = np.exp(mulnx)

    percentiles = [0.01, 0.5, 0.99]
    fitted_percentiles = lognorm.ppf(percentiles, s=slnx, scale=scale)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
    #relative_diff = 100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles

    step_percentiles = 5
    upper_bounnd_perct = 100
    lower_bound_perct = 0

    empirical = np.percentile(data, np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles))
    fitted_perc = lognorm.ppf(np.arange(lower_bound_perct, upper_bounnd_perct, step_percentiles) / 100, s=slnx, scale=scale)
    mse = np.mean((empirical - fitted_perc) ** 2)

    #handle_zero_division
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_diff = np.where(
            empirical_percentiles != 0,
            100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
            np.where(fitted_percentiles != 0, 0, 0)  # If both are 0, diff is 0; if only denominator is 0 (force zero) #handle_zero_division
        )
              
        # For mean_relat_diff, exclude zeros from denominator
        valid_mask = empirical_percentiles != 0
        if np.any(valid_mask):
            relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask]) #handle_zero_division forced division by 3 points
            mean_relat_diff = np.sum(relative_diffs)/3 #forced 3 points division
        else:
            # All empirical values are zero - can't compute relative difference
            mean_relat_diff = np.nan

    
    return {
        'i_class_n': i_class_n,
        'R2': r2,
        'slnx': slnx,
        'mulnx': mulnx,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def run_lognormal_analysis_parallel(data, d, nb_classes, max_workers=None):
    """
    Parallel version using ThreadPoolExecutor (Streamlit-compatible)
    
    Parameters:
    -----------
    data : array-like
        Input data
    d : float
        Offset parameter
    nb_classes : int
        Maximum number of classes to test
    max_workers : int, optional
        Number of threads (default: min(8, nb_classes-1))
    
    Returns:
    --------
    pd.DataFrame
        Summary dataframe with results for each class
    """
    if max_workers is None:
        max_workers = min(8, nb_classes - 1)
    
    rows = []
    class_indices = list(range(2, nb_classes + 1))
    
    # Use ThreadPoolExecutor (works perfectly with Streamlit)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_class = {
            executor.submit(lognormal_class_stats_thread_safe, i_class, data, d): i_class 
            for i_class in class_indices
        }
        
        # Collect results as they complete (with progress tracking)
        completed = 0
        total = len(future_to_class)
        
        for future in as_completed(future_to_class):
            i_class = future_to_class[future]
            completed += 1
            
            try:
                result = future.result()
                row = {
                    'class_index': i_class,
                    'slnx': result['slnx'],
                    'mulnx': result['mulnx'],
                    'R2': result['R2'],
                    'percentile_1%': result['fitted_percentiles'][0],
                    'percentile_50%': result['fitted_percentiles'][1],
                    'percentile_99%': result['fitted_percentiles'][2],
                    'percentile_1%_emp': result['empirical_percentiles'][0],
                    'percentile_50%_emp': result['empirical_percentiles'][1],
                    'percentile_99%_emp': result['empirical_percentiles'][2],
                    'MSE': result['MSE'],
                    'Mean relat diff': result['Mean relat diff'],
                    'relat_diff_1%': result['relative_diff'][0],
                    'relat_diff_50%': result['relative_diff'][1],
                    'relat_diff_99%': result['relative_diff'][2]
                }
                rows.append(row)
                
                # Optional: print progress (comment out in production)
                # print(f"Completed {completed}/{total} classes")
                
            except Exception as e:
                print(f"Error processing class {i_class}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # Sort by class_index before creating DataFrame
    rows.sort(key=lambda x: x['class_index'])
    
    df_summary = pd.DataFrame(rows)
    df_summary.set_index('class_index', inplace=True)
    
    return df_summary

#lois estimee
def lognormal_estimee(data,d):

    mu_x = np.nanmean(data)  
    sigma_x = np.nanstd(data) 

    if mu_x <= 0 or len(data) == 0:
        
        return np.nan, np.nan

    slnx = np.sqrt(np.log(1 + (sigma_x / mu_x) ** 2))
    mulnx = np.log(mu_x / np.sqrt(1 + (sigma_x / mu_x) ** 2))
    scale = np.exp(mulnx)

    percentiles = [0.01, 0.5, 0.99]
    fitted_percentiles = lognorm.ppf(percentiles, s=slnx, scale=scale)
    empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])

    mse = np.mean((empirical_percentiles - fitted_percentiles) ** 2)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_diff = np.where(
            empirical_percentiles != 0,
            100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
            np.where(fitted_percentiles != 0, 0, 0)  # If both are 0, diff is 0; if only denominator is 0 (force zero) #handle_zero_division
        )
             
        # For mean_relat_diff, exclude zeros from denominator
        valid_mask = empirical_percentiles != 0
        if np.any(valid_mask):
            relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask]) #handle_zero_division forced division by 3 points
            mean_relat_diff = np.sum(relative_diffs)/3 #forced 3 points division
        else:
            # All empirical values are zero - can't compute relative difference
            mean_relat_diff = np.nan

    return {
        'i_class_n': 'Estimation',
        'R2': 'NA',
        'slnx': slnx,
        'mulnx': mulnx,
        'fitted_percentiles': fitted_percentiles,
        'empirical_percentiles': empirical_percentiles,
        'MSE': mse,
        'Mean relat diff': mean_relat_diff,
        'relative_diff': relative_diff
    }

def normal_estimee(data, d=0):
    """
    Direct parameter estimation for Normal distribution using Method of Moments
    
    Parameters:
    -----------
    data : array-like
        Input data
    d : float
        Displacement parameter (typically 0 for normal)
    
    Returns:
    --------
    dict : Estimation results including parameters and quality metrics
    """
    try:
        # Shift data if needed
        shifted_data = data - d
        
        # Method of Moments estimators
        mu = np.mean(shifted_data)
        sigma = np.std(shifted_data, ddof=1)  # Sample standard deviation
        
        if sigma <= 0:
            return None
        
        # Calculate percentiles
        percentiles = [0.01, 0.5, 0.99]
        fitted_percentiles = norm.ppf(percentiles, loc=mu, scale=sigma) + d
        empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
        
        # MSE calculation
        step_percentiles = 5
        empirical = np.percentile(data, np.arange(0, 100, step_percentiles))
        fitted_perc = norm.ppf(np.arange(0, 100, step_percentiles) / 100, loc=mu, scale=sigma) + d
        mse = np.mean((empirical - fitted_perc) ** 2)
        
        # Relative difference calculation
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_diff = np.where(
                empirical_percentiles != 0,
                100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
                np.where(fitted_percentiles != 0, 0, 0)
            )
            
            valid_mask = empirical_percentiles != 0
            if np.any(valid_mask):
                relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
                mean_relat_diff = np.sum(relative_diffs) / 3
            else:
                mean_relat_diff = np.nan
        
        return {
            'i_class_n': 'Estimation',
            'R2': np.nan,  # Not applicable for estimation
            'mu': mu + d,  # Add back displacement
            'sigma': sigma,
            'fitted_percentiles': fitted_percentiles,
            'empirical_percentiles': empirical_percentiles,
            'MSE': mse,
            'Mean relat diff': mean_relat_diff,
            'relative_diff': relative_diff
        }
        
    except Exception as e:
        print(f"Error in normal_estimee: {e}")
        return None


def beta_estimee(data, d=0):
    """
    Direct parameter estimation for Beta distribution using Method of Moments
    
    Note: Beta distribution requires data in [0,1], so we scale the data
    """
    try:
        # Scale data to [0, 1]
        data_min = np.min(data)
        data_max = np.max(data)
        
        if data_max == data_min:
            return None
        
        scaled_data = (data - data_min) / (data_max - data_min)
        
        # Ensure values are strictly in (0, 1)
        epsilon = 1e-6
        scaled_data = np.clip(scaled_data, epsilon, 1 - epsilon)
        
        # Method of Moments estimators
        mean = np.mean(scaled_data)
        var = np.var(scaled_data, ddof=1)
        
        if var <= 0 or var >= mean * (1 - mean):
            # Use MLE instead
            from scipy.stats import beta as beta_dist
            a_mle, b_mle, loc, scale = beta_dist.fit(scaled_data, floc=0, fscale=1)
            alpha = a_mle
            beta_param = b_mle
        else:
            # Method of Moments
            common = mean * (1 - mean) / var - 1
            alpha = mean * common
            beta_param = (1 - mean) * common
        
        # Calculate percentiles (in original scale)
        percentiles = [0.01, 0.5, 0.99]
        fitted_percentiles_scaled = beta.ppf(percentiles, a=alpha, b=beta_param)
        fitted_percentiles = data_min + fitted_percentiles_scaled * (data_max - data_min)
        empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
        
        # MSE calculation
        percent_range = np.arange(0, 100, 5)
        empirical = np.percentile(data, percent_range)
        fitted_scaled = beta.ppf(percent_range / 100, a=alpha, b=beta_param)
        fitted = data_min + fitted_scaled * (data_max - data_min)
        mse = np.mean((empirical - fitted) ** 2)
        
        # Relative difference
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_diff = np.where(
                empirical_percentiles != 0,
                100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
                np.where(fitted_percentiles != 0, 0, 0)
            )
            
            valid_mask = empirical_percentiles != 0
            if np.any(valid_mask):
                relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
                mean_relat_diff = np.sum(relative_diffs) / 3
            else:
                mean_relat_diff = np.nan
        
        return {
            'i_class_n': 'Estimation',
            'R2': np.nan,
            'alpha': alpha,
            'beta': beta_param,
            'data_min': data_min,
            'data_max': data_max,
            'fitted_percentiles': fitted_percentiles,
            'empirical_percentiles': empirical_percentiles,
            'MSE': mse,
            'Mean relat diff': mean_relat_diff,
            'relative_diff': relative_diff
        }
        
    except Exception as e:
        print(f"Error in beta_estimee: {e}")
        return None


def weibull_estimee(data, d=0):
    """
    Direct parameter estimation for Weibull distribution using MLE
    (Method of Moments is complex for Weibull, so we use MLE)
    """
    try:
        shifted_data = data - d
        
        if np.any(shifted_data <= 0):
            # Adjust d to ensure all data is positive
            d = np.min(data) - 1e-6
            shifted_data = data - d
        
        # Use scipy's MLE fit
        from scipy.stats import weibull_min
        c, loc, scale = weibull_min.fit(shifted_data, floc=0)
        
        beta_shape = c
        lambda_scale = scale
        
        # Calculate percentiles
        percentiles = [0.01, 0.5, 0.99]
        fitted_percentiles = weibull_min.ppf(percentiles, c=beta_shape, scale=lambda_scale) + d
        empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
        
        # MSE calculation
        percent_range = np.arange(0, 100, 5)
        empirical = np.percentile(data, percent_range)
        fitted = weibull_min.ppf(percent_range / 100, c=beta_shape, scale=lambda_scale) + d
        mse = np.mean((empirical - fitted) ** 2)
        
        # Relative difference
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_diff = np.where(
                empirical_percentiles != 0,
                100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
                np.where(fitted_percentiles != 0, 0, 0)
            )
            
            valid_mask = empirical_percentiles != 0
            if np.any(valid_mask):
                relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
                mean_relat_diff = np.sum(relative_diffs) / 3
            else:
                mean_relat_diff = np.nan
        
        return {
            'i_class_n': 'Estimation',
            'R2': np.nan,
            'beta_shape': beta_shape,
            'lambda_scale': lambda_scale,
            'fitted_percentiles': fitted_percentiles,
            'empirical_percentiles': empirical_percentiles,
            'MSE': mse,
            'Mean relat diff': mean_relat_diff,
            'relative_diff': relative_diff
        }
        
    except Exception as e:
        print(f"Error in weibull_estimee: {e}")
        return None


def gamma_estimee(data, d=0):
    """
    Direct parameter estimation for Gamma distribution using Method of Moments
    """
    try:
        shifted_data = data - d
        
        if np.any(shifted_data <= 0):
            d = np.min(data) - 1e-6
            shifted_data = data - d
        
        # Method of Moments estimators
        mean = np.mean(shifted_data)
        var = np.var(shifted_data, ddof=1)
        
        if var <= 0 or mean <= 0:
            return None
        
        # k = mean^2 / variance
        # theta = variance / mean
        k_shape = (mean ** 2) / var
        theta_scale = var / mean
        
        # Calculate percentiles
        percentiles = [0.01, 0.5, 0.99]
        fitted_percentiles = gamma.ppf(percentiles, a=k_shape, scale=theta_scale) + d
        empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
        
        # MSE calculation
        percent_range = np.arange(0, 100, 5)
        empirical = np.percentile(data, percent_range)
        fitted = gamma.ppf(percent_range / 100, a=k_shape, scale=theta_scale) + d
        mse = np.mean((empirical - fitted) ** 2)
        
        # Relative difference
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_diff = np.where(
                empirical_percentiles != 0,
                100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
                np.where(fitted_percentiles != 0, 0, 0)
            )
            
            valid_mask = empirical_percentiles != 0
            if np.any(valid_mask):
                relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
                mean_relat_diff = np.sum(relative_diffs) / 3
            else:
                mean_relat_diff = np.nan
        
        return {
            'i_class_n': 'Estimation',
            'R2': np.nan,
            'k_shape': k_shape,
            'theta_scale': theta_scale,
            'fitted_percentiles': fitted_percentiles,
            'empirical_percentiles': empirical_percentiles,
            'MSE': mse,
            'Mean relat diff': mean_relat_diff,
            'relative_diff': relative_diff
        }
        
    except Exception as e:
        print(f"Error in gamma_estimee: {e}")
        return None


def exponential_estimee(data, d=0):
    """
    Direct parameter estimation for Exponential distribution using Method of Moments
    """
    try:
        shifted_data = data - d
        
        if np.any(shifted_data <= 0):
            d = np.min(data) - 1e-6
            shifted_data = data - d
        
        # Method of Moments estimator
        # For exponential: lambda = 1/mean
        mean = np.mean(shifted_data)
        
        if mean <= 0:
            return None
        
        lambda_inv = mean  # scale parameter = 1/lambda = mean
        
        # Calculate percentiles
        percentiles = [0.01, 0.5, 0.99]
        fitted_percentiles = expon.ppf(percentiles, scale=lambda_inv) + d
        empirical_percentiles = np.percentile(data, [p * 100 for p in percentiles])
        
        # MSE calculation
        percent_range = np.arange(0, 100, 5)
        empirical = np.percentile(data, percent_range)
        fitted = expon.ppf(percent_range / 100, scale=lambda_inv) + d
        mse = np.mean((empirical - fitted) ** 2)
        
        # Relative difference
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_diff = np.where(
                empirical_percentiles != 0,
                100 * (fitted_percentiles - empirical_percentiles) / empirical_percentiles,
                np.where(fitted_percentiles != 0, 0, 0)
            )
            
            valid_mask = empirical_percentiles != 0
            if np.any(valid_mask):
                relative_diffs = abs(100 * (fitted_percentiles[valid_mask] - empirical_percentiles[valid_mask]) / empirical_percentiles[valid_mask])
                mean_relat_diff = np.sum(relative_diffs) / 3
            else:
                mean_relat_diff = np.nan
        
        return {
            'i_class_n': 'Estimation',
            'R2': np.nan,
            'lambda_inv': lambda_inv,
            'fitted_percentiles': fitted_percentiles,
            'empirical_percentiles': empirical_percentiles,
            'MSE': mse,
            'Mean relat diff': mean_relat_diff,
            'relative_diff': relative_diff
        }
        
    except Exception as e:
        print(f"Error in exponential_estimee: {e}")
        return None

def run_lognormal_analysis(data, d, nb_classes):
    rows = []

    for i_class in range(2, nb_classes + 1):
        result = lognormal_class_stats(i_class)
        # Extract needed info and add class index explicitly
        row = {
            'class_index': i_class,
            'slnx': result['slnx'],
            'mulnx': result['mulnx'],
            'R2': result['R2'],
            'percentile_1%': result['fitted_percentiles'][0],
            'percentile_50%': result['fitted_percentiles'][1],
            'percentile_99%': result['fitted_percentiles'][2],
            'percentile_1%_emp': result['empirical_percentiles'][0],
            'percentile_50%_emp': result['empirical_percentiles'][1],
            'percentile_99%_emp': result['empirical_percentiles'][2],
            'MSE':result['MSE'],
            'Mean relat diff':result['Mean relat diff'],
            'relat_diff_1%': result['relative_diff'][0],
            'relat_diff_50%': result['relative_diff'][1],
            'relat_diff_99%': result['relative_diff'][2]
        }
        rows.append(row)

    df_summary = pd.DataFrame(rows)
    df_summary.set_index('class_index', inplace=True)  # set class index as dataframe index

    return df_summary

def plot_lognormal_from_params(data,N_bins, i_class,d, ulnx, slnx,R2,perso_title):
    # Calculate shape and scale from μ and σ of ln(x)
    shape = slnx                  # shape = σ
    loc = d                       # loc = d (often 0)
    scale = np.exp(ulnx)         # scale = exp(μ)

    # Histogram (percentage scale)
    count, bins, _ = plt.hist(
        data, bins=N_bins, 
        alpha=0.4, color='gray', edgecolor='black',
        #weights=np.ones_like(data)* 10. / len(data),
        label='Sample histogram'
        ,density=True
    )

    # Plot lognormal PDF
    x = np.linspace(min(data), max(data), 1000)
    pdf = lognorm.pdf(x, shape, loc=loc, scale=scale) #* 100
    plt.plot(x, pdf, 'k-', lw=2, label='Probability density')

    # Compute percentiles
    p1 = lognorm.ppf(0.01, shape, loc=loc, scale=scale)
    p50 = lognorm.ppf(0.50, shape, loc=loc, scale=scale)
    p99 = lognorm.ppf(0.99, shape, loc=loc, scale=scale)

    plt.axvline(p1, color='blue', linestyle='-', label='1%: {:.2f}'.format(p1))
    plt.axvline(p50, color='green', linestyle='-', label='50%: {:.2f}'.format(p50))
    plt.axvline(p99, color='red', linestyle='-', label='99%: {:.2f}'.format(p99))

    # Labels and legend
    plt.xlabel("Value")
    plt.ylabel("Effective (%)")
    plt.title(f"{perso_title}"  )
    plt.legend(loc="upper right")

     # Separate parameter box (cleaned up format)
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"$d$ = {d:.3f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\mu_{{\\ln(x)}}$ = {ulnx:.3f}\n"
        f"$\\sigma_{{\\ln(x)}}$ = {slnx:.3f}"
    )
    plt.text(
        0.98, 0.40,
        param_text,
        ha='right', va='bottom',
        transform=plt.gca().transAxes,
        bbox=dict(boxstyle="round,pad=0.4", 
                  facecolor="lightyellow",
                  edgecolor="black", 
                  alpha=0.8)
    )
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_lognormal_streamlit001(data, N_bins, i_class, d, ulnx, slnx, R2, perso_title,show_hist,
                            show_model_pdf,
                            show_model_cdf,
                            show_estimated_pdf,
                            show_estimated_cdf,
                            show_scatter):
    fig, ax = plt.subplots(figsize=(8, 5))
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
     
    if show_model_pdf:
        # Plot modelled probability density function
        x = np.linspace(min(data), max(data), 100)
        # Example lognormal pdf with params from ulnx, slnx (adjust if needed)
        from scipy.stats import lognorm
        pdf = lognorm.pdf(x, s=slnx, scale=np.exp(ulnx))
        ax.plot(x, pdf, label="Modelled PDF")

    if show_model_cdf:
        x = np.linspace(min(data), max(data), 100)
        from scipy.stats import lognorm
        cdf = lognorm.cdf(x, s=slnx, scale=np.exp(ulnx))
        ax.plot(x, cdf, label="Modelled CDF")

    if show_estimated_pdf:
        # Add estimated PDF plotting here if applicable
        pass

    if show_estimated_cdf:
        # Add estimated CDF plotting here if applicable
        pass

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, label="Sample data (scatter)", color="red", marker="|")
    # Calculate shape and scale from μ and σ of ln(x)
    shape = slnx
    loc = d
    scale = np.exp(ulnx)
    
    # Plot lognormal PDF
    x = np.linspace(min(data), max(data), 1000)
    pdf = lognorm.pdf(x, shape, loc=loc, scale=scale) #* 100
    plt.plot(x, pdf, 'k-', lw=2, label='Probability density')

    # Percentiles
    p1 = lognorm.ppf(0.01, shape, loc=loc, scale=scale)
    p50 = lognorm.ppf(0.50, shape, loc=loc, scale=scale)
    p99 = lognorm.ppf(0.99, shape, loc=loc, scale=scale)

    ax.axvline(p1, color='blue', linestyle='-', label='1%: {:,.2f}'.format(p1))
    ax.axvline(p50, color='green', linestyle='-', label='50%: {:,.2f}'.format(p50))
    ax.axvline(p99, color='red', linestyle='-', label='99%: {:,.2f}'.format(p99))

    ax.set_xlabel("Value")
    ax.set_ylabel("Effective (%)")
    ax.set_title(f"{perso_title}")
    ax.legend(loc="upper right")

    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"$d$ = {d:.3f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\mu_{{\\ln(x)}}$ = {ulnx:.3f}\n"
        f"$\\sigma_{{\\ln(x)}}$ = {slnx:.3f}"
    )

    ax.text(
        0.98, 0.40,
        param_text,
        ha='right', va='bottom',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8)
    )

    ax.grid(True)
    st.pyplot(fig)

def plot_lognormal_streamlit_old(data, N_bins, i_class, d, ulnx, slnx, R2, perso_title, show_hist,show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(10, 6))  # Made wider for better legend visibility
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    # Calculate shape and scale from μ and σ of ln(x)
    shape = slnx
    loc = d
    scale = np.exp(ulnx)
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = lognorm.pdf(x, shape, loc=loc, scale=scale)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = lognorm.cdf(x, shape, loc=loc, scale=scale)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    # PDF percentiles
    p1_pdf = lognorm.ppf(0.01, shape, loc=loc, scale=scale)
    p50_pdf = lognorm.ppf(0.50, shape, loc=loc, scale=scale)
    p99_pdf = lognorm.ppf(0.99, shape, loc=loc, scale=scale)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # ✅ NEW: Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.2f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.2f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.2f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.2f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.2f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.2f}')

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    
    # ✅ NEW: Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # ✅ NEW: Enhanced parameter text with comparison
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"$d$ = {d:.3f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\mu_{{\\ln(x)}}$ = {ulnx:.3f}\n"
        f"$\\sigma_{{\\ln(x)}}$ = {slnx:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,  # Moved to top-left to avoid legend
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)


def plot_lognormal_streamlit(data, N_bins, i_class, d, ulnx, slnx, R2, perso_title, show_hist, show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    """
    Plot lognormal distribution with support for both class-based and estimation methods
    
    Parameters:
    -----------
    i_class : int or str
        Class number (int) for class-based modeling, or "Estimation" (str) for fallback method
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    # Calculate shape and scale from μ and σ of ln(x)
    shape = slnx
    loc = d
    scale = np.exp(ulnx)
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = lognorm.pdf(x, shape, loc=loc, scale=scale)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = lognorm.cdf(x, shape, loc=loc, scale=scale)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    p1_pdf = lognorm.ppf(0.01, shape, loc=loc, scale=scale)
    p50_pdf = lognorm.ppf(0.50, shape, loc=loc, scale=scale)
    p99_pdf = lognorm.ppf(0.99, shape, loc=loc, scale=scale)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.2f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.2f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.2f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.2f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.2f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.2f}')

    ax.set_xlabel("Value", fontsize=11, fontweight='bold')
    ax.set_ylabel("Density", fontsize=11, fontweight='bold')
    ax.set_title(f"{perso_title}", fontsize=12, fontweight='bold')
    
    # Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

    # ✅ FIX: Check if i_class is string or number
    is_estimation = isinstance(i_class, str)
    
    if is_estimation:
        # ✅ Estimation method - no R², different formatting
        param_text = (
            f"Method: {i_class}\n"
            f"(Method of Moments)\n\n"
            f"$d$ = {d:.3f}\n"
            f"$\\mu_{{\\ln(x)}}$ = {ulnx:.3f}\n"
            f"$\\sigma_{{\\ln(x)}}$ = {slnx:.3f}\n\n"
            f"Percentile Differences:\n"
            f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
            f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
            f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
        )
        box_color = "lightyellow"
        box_edge = "orange"
        box_linewidth = 2
    else:
        # ✅ Class-based method - include R² and class number
        param_text = (
            f"Class n° = {i_class:.0f}\n"
            f"$d$ = {d:.3f}\n"
            f"R² = {R2*100:.2f} %\n"
            f"$\\mu_{{\\ln(x)}}$ = {ulnx:.3f}\n"
            f"$\\sigma_{{\\ln(x)}}$ = {slnx:.3f}\n\n"
            f"Percentile Differences:\n"
            f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
            f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
            f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
        )
        box_color = "lightyellow"
        box_edge = "black"
        box_linewidth = 1

    ax.text(
        0.02, 0.98,
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=box_color,
                  edgecolor=box_edge,
                  linewidth=box_linewidth,
                  alpha=0.9),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    
    return fig

def plot_normal_streamlit(data, N_bins, i_class, mu, sigma, R2, perso_title, show_hist,
                         show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = norm.pdf(x, loc=mu, scale=sigma)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = norm.cdf(x, loc=mu, scale=sigma)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    # PDF percentiles
    p1_pdf = norm.ppf(0.01, loc=mu, scale=sigma)
    p50_pdf = norm.ppf(0.50, loc=mu, scale=sigma)
    p99_pdf = norm.ppf(0.99, loc=mu, scale=sigma)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # ✅ NEW: Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.0f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.0f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.0f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.0f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.0f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.0f}')

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\mu$ = {mu:.3f}\n"
        f"$\\sigma$ = {sigma:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

def plot_beta_streamlit(data, N_bins, i_class, alpha, beta_param, R2, perso_title, show_hist,
                       show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(12, 6))  # Made wider for better legend visibility
    
    # Scale data to [0,1] for visualization
    data_min, data_max = min(data), max(data)
    scaled_data = (data - data_min) / (data_max - data_min)
    
    if show_hist:
        ax.hist(scaled_data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram (scaled)")
    
    x = np.linspace(0, 1, 1000)  # Beta is defined on [0,1]
    
    if show_model_pdf:
        pdf = beta.pdf(x, a=alpha, b=beta_param)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = beta.cdf(x, a=alpha, b=beta_param)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(scaled_data)
        ax.scatter(scaled_data, y, color="red", marker="|", alpha=0.5, label="Data points (scaled)")

    # Calculate percentiles
    # PDF percentiles (scaled [0,1])
    p1_pdf_scaled = beta.ppf(0.01, a=alpha, b=beta_param)
    p50_pdf_scaled = beta.ppf(0.50, a=alpha, b=beta_param)
    p99_pdf_scaled = beta.ppf(0.99, a=alpha, b=beta_param)
    
    # PDF percentiles (original scale)
    p1_pdf = p1_pdf_scaled * (data_max - data_min) + data_min
    p50_pdf = p50_pdf_scaled * (data_max - data_min) + data_min
    p99_pdf = p99_pdf_scaled * (data_max - data_min) + data_min
    
    # Empirical percentiles (original scale)
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)
    
    # Empirical percentiles (scaled [0,1])
    p1_emp_scaled = (p1_emp - data_min) / (data_max - data_min)
    p50_emp_scaled = (p50_emp - data_min) / (data_max - data_min)
    p99_emp_scaled = (p99_emp - data_min) / (data_max - data_min)

    # ✅ NEW: Add both PDF and empirical percentile lines (on scaled plot)
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf_scaled, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.0f}')
    ax.axvline(p50_pdf_scaled, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.0f}')
    ax.axvline(p99_pdf_scaled, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.0f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp_scaled, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.0f}')
    ax.axvline(p50_emp_scaled, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.0f}')
    ax.axvline(p99_emp_scaled, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.0f}')

    ax.set_xlabel("Value (scaled to [0,1])")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    
    # ✅ NEW: Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # Add a second x-axis with the original scale
    ax2 = ax.twiny()
    ax2.set_xlim(data_min, data_max)
    ax2.set_xlabel("Original Value")

    # ✅ NEW: Enhanced parameter text with comparison
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\alpha$ = {alpha:.3f}\n"
        f"$\\beta$ = {beta_param:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,  # Moved to top-left to avoid legend
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

def plot_weibull_streamlit(data, N_bins, i_class, beta_shape, lambda_scale, R2, perso_title, show_hist,
                          show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(10, 6))  # Made wider for better legend visibility
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = weibull_min.pdf(x, c=beta_shape, scale=lambda_scale)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = weibull_min.cdf(x, c=beta_shape, scale=lambda_scale)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    # PDF percentiles
    p1_pdf = weibull_min.ppf(0.01, c=beta_shape, scale=lambda_scale)
    p50_pdf = weibull_min.ppf(0.50, c=beta_shape, scale=lambda_scale)
    p99_pdf = weibull_min.ppf(0.99, c=beta_shape, scale=lambda_scale)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # ✅ NEW: Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.0f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.0f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.0f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.0f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.0f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.0f}')

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    
    # ✅ NEW: Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # ✅ NEW: Enhanced parameter text with comparison
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\beta$ (shape) = {beta_shape:.3f}\n"
        f"$\\lambda$ (scale) = {lambda_scale:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,  # Moved to top-left to avoid legend
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

def plot_gamma_streamlit(data, N_bins, i_class, k_shape, theta_scale, R2, perso_title, show_hist,
                        show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(10, 6))  # Made wider for better legend visibility
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = gamma.pdf(x, a=k_shape, scale=theta_scale)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = gamma.cdf(x, a=k_shape, scale=theta_scale)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    # PDF percentiles
    p1_pdf = gamma.ppf(0.01, a=k_shape, scale=theta_scale)
    p50_pdf = gamma.ppf(0.50, a=k_shape, scale=theta_scale)
    p99_pdf = gamma.ppf(0.99, a=k_shape, scale=theta_scale)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # ✅ NEW: Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.0f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.0f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.0f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.0f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.0f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.0f}')

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    
    # ✅ NEW: Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # ✅ NEW: Enhanced parameter text with comparison
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$k$ (shape) = {k_shape:.3f}\n"
        f"$\\theta$ (scale) = {theta_scale:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,  # Moved to top-left to avoid legend
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

def plot_exponential_streamlit(data, N_bins, i_class, lambda_inv, R2, perso_title, show_hist,
                              show_model_pdf, show_model_cdf, show_estimated_pdf, show_estimated_cdf, show_scatter):
    fig, ax = plt.subplots(figsize=(10, 6))  # Made wider for better legend visibility
    
    if show_hist:
        ax.hist(data, bins=N_bins, density=True, alpha=0.4, color='gray', edgecolor='black', label="Sample histogram")
    
    x = np.linspace(min(data), max(data), 1000)
    
    if show_model_pdf:
        pdf = expon.pdf(x, scale=lambda_inv)
        ax.plot(x, pdf, 'k-', lw=2, label='Probability density')
    
    if show_model_cdf:
        cdf = expon.cdf(x, scale=lambda_inv)
        ax.plot(x, cdf, 'b-', lw=2, label='Cumulative distribution')

    if show_scatter:
        y = np.zeros_like(data)
        ax.scatter(data, y, color="red", marker="|", alpha=0.5, label="Data points")

    # Calculate percentiles
    # PDF percentiles
    p1_pdf = expon.ppf(0.01, scale=lambda_inv)
    p50_pdf = expon.ppf(0.50, scale=lambda_inv)
    p99_pdf = expon.ppf(0.99, scale=lambda_inv)
    
    # Empirical percentiles
    p1_emp = np.percentile(data, 1)
    p50_emp = np.percentile(data, 50)
    p99_emp = np.percentile(data, 99)

    # ✅ NEW: Add both PDF and empirical percentile lines
    # PDF percentile lines (dotted)
    ax.axvline(p1_pdf, color='blue', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'1% PDF: {p1_pdf:,.0f}')
    ax.axvline(p50_pdf, color='green', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'50% PDF: {p50_pdf:,.0f}')
    ax.axvline(p99_pdf, color='red', linestyle=':', alpha=0.7, linewidth=2, 
               label=f'99% PDF: {p99_pdf:,.0f}')
    
    # Empirical percentile lines (solid)
    ax.axvline(p1_emp, color='blue', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'1% Sample: {p1_emp:,.0f}')
    ax.axvline(p50_emp, color='green', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'50% Sample: {p50_emp:,.0f}')
    ax.axvline(p99_emp, color='red', linestyle='-', linewidth=2, alpha=0.9, 
               label=f'99% Sample: {p99_emp:,.0f}')

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"{perso_title}")
    
    # ✅ NEW: Improved legend positioning
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # ✅ NEW: Enhanced parameter text with comparison
    param_text = (
        f"Class n° = {i_class:.0f}\n"
        f"R² = {R2*100:.2f} %\n"
        f"$\\lambda^{{-1}}$ (scale) = {lambda_inv:.3f}\n\n"
        f"Percentile Differences:\n"
        f"1%: {((p1_pdf/p1_emp - 1)*100):+.1f}%\n"
        f"50%: {((p50_pdf/p50_emp - 1)*100):+.1f}%\n"
        f"99%: {((p99_pdf/p99_emp - 1)*100):+.1f}%"
    )

    ax.text(
        0.02, 0.98,  # Moved to top-left to avoid legend
        param_text,
        ha='left', va='top',
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="lightyellow",
                  edgecolor="black",
                  alpha=0.8),
        fontsize=9
    )

    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


def check_mrd_threshold_and_fallback_old(model_df, data, d, mrd_threshold):
   
    min_mrd = model_df['Mean relat diff'].min()
    best_class_idx = model_df['Mean relat diff'].idxmin()
    
    if min_mrd > mrd_threshold:
        # All classes exceed threshold - use estimation fallback
        st.warning(f"⚠️ **All modeled classes have MRD > {mrd_threshold}%**")
        st.info(f"🔄 **Fallback activated:** Using direct parameter estimation (Method of Moments)")
        
        fallback_result = lognormal_estimee(data, d)
        
        if fallback_result is None:
            st.error("❌ Fallback estimation also failed. Data may not be suitable for lognormal modeling.")
            return {
                'status': 'failed',
                'min_mrd': min_mrd,
                'threshold': mrd_threshold,
                'use_fallback': False,
                'result': None
            }
        
        return {
            'status': 'fallback',
            'min_mrd': min_mrd,
            'threshold': mrd_threshold,
            'use_fallback': True,
            'result': fallback_result,
            'best_class_idx': None
        }
    else:
        # At least one class is acceptable
        return {
            'status': 'success',
            'min_mrd': min_mrd,
            'threshold': mrd_threshold,
            'use_fallback': False,
            'result': None,
            'best_class_idx': best_class_idx
        }

def check_mrd_threshold_and_fallback(model_df, data, d, mrd_threshold, distribution_type="lognormal"):
    """
    Check if MRD threshold is exceeded and trigger fallback estimation
    
    Parameters:
    -----------
    model_df : DataFrame
        Model results from class-based fitting
    data : array-like
        Input data
    d : float
        Displacement parameter
    mrd_threshold : float
        MRD threshold percentage
    distribution_type : str
        Type of distribution ('lognormal', 'normal', 'beta', 'weibull', 'gamma', 'exponential')
    
    Returns:
    --------
    dict : Fallback status and results
    """

    # Get minimum relative difference across P1%, P50%, P99% for each class

    min_p1 = model_df['relat_diff_1%'].abs().min()
    min_p50 = model_df['relat_diff_50%'].abs().min()
    min_p99 = model_df['relat_diff_99%'].abs().min()

    #print(f"###################################################\n min mrd per percentile \n min p1% : {min_p1},min p50% : {min_p50},min p99% : {min_p99} \n ############################################### \n")
    best_class_idx = model_df['Mean relat diff'].idxmin()
    min_mrd = model_df['Mean relat diff'].min()
    
    if min_p1 > mrd_threshold or min_p50 > mrd_threshold or min_p99 > mrd_threshold:
        # All classes exceed threshold - use estimation fallback
        st.warning(f"⚠️ **All modeled classes have MRD > {mrd_threshold}%**")
        st.info(f"🔄 **Fallback activated:** Using direct parameter estimation (Method of Moments)")
        
        # ✅ NEW: Select appropriate estimation function based on distribution type
        estimation_functions = {
            'lognormal': lognormal_estimee,
            'normal': normal_estimee,
            'beta': beta_estimee,
            'weibull': weibull_estimee,
            'gamma': gamma_estimee,
            'exponential': exponential_estimee
        }
        
        estimee_func = estimation_functions.get(distribution_type)
        
        if estimee_func is None:
            st.error(f"❌ Fallback not implemented for {distribution_type} distribution")
            return {
                'status': 'failed',
                'min_mrd': min_mrd,
                'threshold': mrd_threshold,
                'use_fallback': False,
                'result': None,
                'best_class_idx': best_class_idx
            }
        
        fallback_result = estimee_func(data, d)
        
        if fallback_result is None:
            st.error(f"❌ Fallback estimation failed for {distribution_type}. Data may not be suitable for this distribution.")
            return {
                'status': 'failed',
                'min_mrd': min_mrd,
                'threshold': mrd_threshold,
                'use_fallback': False,
                'result': None,
                'best_class_idx': best_class_idx
            }
        
        return {
            'status': 'fallback',
            'min_mrd': min_mrd,
            'threshold': mrd_threshold,
            'use_fallback': True,
            'result': fallback_result,
            'best_class_idx': None,
            'distribution_type': distribution_type
        }
    else:
        # At least one class is acceptable
        return {
            'status': 'success',
            'min_mrd': min_mrd,
            'threshold': mrd_threshold,
            'use_fallback': False,
            'result': None,
            'best_class_idx': best_class_idx,
            'distribution_type': distribution_type
        }
def streamlit_web_page(df, data_param, nb_classes,mrd_threshold):

    st.set_page_config(
        page_title="MPF Modeling Tool - Streamlite",  # ✅ This sets the browser tab name
        page_icon="📊",  # ✅ Optional: adds an icon to the tab
        layout="wide",
        initial_sidebar_state="collapsed"  # ✅ Optional: starts with sidebar collapsed
    )
    st.title("Automated MPF modelisation")
    #-------------------- U.i & U;X  optimization -----------------------------------------------------------
    def initialize_session_state():
        """Initialize all session state variables"""
        defaults = {
            # Data states
            "uploaded_file_id": None,
            "selected_column": None,
            "raw_data": None,
            "data_processed": False,
            
            # Model states  
            "model_df": None,
            "model_calculated": False,
            "selected_distribution": "lognormal",
            "current_fit_result": None,
            
            # UI states
            "selected_class": None,
            "best_distribution": "lognormal",
            
            # Flags for what needs recalculation
            "needs_data_processing": False,
            "needs_model_recalc": False,
            "needs_fit_recalc": False,
        }
        
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def get_file_id(uploaded_file):
        """Generate unique ID for uploaded file"""
        if uploaded_file is None:
            return None
        return f"{uploaded_file.name}_{uploaded_file.size}_{hash(uploaded_file.getvalue())}"

    def check_data_changes(uploaded_file, selected_column):
        """Check if data-related inputs have changed"""
        file_id = get_file_id(uploaded_file)
        
        file_changed = file_id != st.session_state.uploaded_file_id
        column_changed = selected_column != st.session_state.selected_column
        
        if file_changed or column_changed:
            st.session_state.uploaded_file_id = file_id
            st.session_state.selected_column = selected_column
            st.session_state.needs_data_processing = True
            st.session_state.needs_model_recalc = True
            st.session_state.needs_fit_recalc = True
            return True
        return False

    def process_data(uploaded_file, selected_column):
        """Process data only when needed"""
        if not st.session_state.needs_data_processing:
            return st.session_state.raw_data
        
        try:
            df_upload = pd.read_excel(uploaded_file)
            data_series = df_upload[selected_column].dropna()
            
            if not data_series.empty:
                st.session_state.raw_data = data_series.values
                st.session_state.data_processed = True
                st.session_state.needs_data_processing = False
                return st.session_state.raw_data
            else:
                st.error("❌ No valid data found in the selected column.")
                return None
                
        except Exception as e:
            st.error(f"Error processing data: {e}")
            return None

    def calculate_model_summary_old(data, nb_classes):
        """Calculate model summary only when needed"""
        if not st.session_state.needs_model_recalc and st.session_state.model_df is not None:
            return st.session_state.model_df
        
        if data is None:
            return None
            
        with st.spinner("🔄 Calculating model summary..."):
            # ✅ CRITICAL: Update global variables for the analysis functions
            global N_data, data_min, data_max, d
            globals()['data'] = data  # ✅ ADD THIS LINE
            N_data = len(data)
            data_min = min(data)
            data_max = max(data)
            d = 0
            
            summary_df = run_lognormal_analysis_parallel(data, 0, nb_classes,max_workers=6)
            model_df = summary_df.iloc[2:]
            
            st.session_state.model_df = model_df
            st.session_state.model_calculated = True
            st.session_state.needs_model_recalc = False
            
            return model_df
        
    def calculate_model_summary(data, nb_classes, mrd_threshold):
        """Calculate model summary with MRD threshold check"""
        if not st.session_state.needs_model_recalc and st.session_state.model_df is not None:
            return st.session_state.model_df
        
        if data is None:
            return None
            
        with st.spinner("🔄 Calculating model summary..."):
            global N_data, data_min, data_max, d
            globals()['data'] = data
            N_data = len(data)
            data_min = min(data)
            data_max = max(data)
            d = 0
            
            # Run parallel analysis
            summary_df = run_lognormal_analysis_parallel(data, 0, nb_classes, max_workers=6)
            model_df = summary_df.iloc[2:]
            
            # ✅ NEW: Check MRD threshold
            fallback_check = check_mrd_threshold_and_fallback(model_df, data, d, mrd_threshold,distribution_type=st.session_state.get("selected_distribution", "lognormal"))
            
            # Store both model_df and fallback status
            st.session_state.model_df = model_df
            st.session_state.fallback_status = fallback_check
            st.session_state.model_calculated = True
            st.session_state.needs_model_recalc = False
            
            return model_df
    def calculate_distribution_fit(data, distribution_type, nb_classes):
        """Calculate distribution fit with caching and error handling"""
        
        if data is None:
            return None
        
        # ✅ CRITICAL: Update global variables FIRST
        global N_data, data_min, data_max, d
        N_data = len(data)
        data_min = min(data)
        data_max = max(data)
        d = 0
        
        # ✅ CRITICAL: Make sure 'data' global is also updated
        globals()['data'] = data
        
        try:
            # ✅ Distribution calculation mapping
            distribution_functions = {
                "lognormal": lognormal_class_stats,
                "normal": normal_class_stats,
                "beta": beta_class_stats,
                "weibull": weibull_class_stats,
                "gamma": gamma_class_stats,
                "exponential": exponential_class_stats
            }
            
            calc_function = distribution_functions.get(distribution_type)
            if calc_function is None:
                st.error(f"❌ Unknown distribution type: {distribution_type}")
                return None
            
            # ✅ Calculate result - this calls the right function
            fit_result = calc_function(nb_classes)
            
            # Cache the result
            st.session_state["current_fit_result"] = fit_result
            
            return fit_result
            
        except Exception as e:
            st.error(f"❌ Error calculating {distribution_type} fit: {str(e)}")
            return None

    def generate_parameter_text(distribution_type, fit_result):
        """Generate parameter text based on distribution type"""
        try:
            if distribution_type == "lognormal":
                return f"σ (slnx): {fit_result['slnx']:.4f}, μ (mulnx): {fit_result['mulnx']:.4f}"
            elif distribution_type == "normal":
                return f"μ: {fit_result['mu']:.4f}, σ: {fit_result['sigma']:.4f}"
            elif distribution_type == "beta":
                return f"α: {fit_result['alpha']:.4f}, β: {fit_result['beta']:.4f}"
            elif distribution_type == "weibull":
                return f"β (shape): {fit_result['beta_shape']:.4f}, λ (scale): {fit_result['lambda_scale']:.4f}"
            elif distribution_type == "gamma":
                return f"k (shape): {fit_result['k_shape']:.4f}, θ (scale): {fit_result['theta_scale']:.4f}"
            elif distribution_type == "exponential":
                return f"λ⁻¹ (scale): {fit_result['lambda_inv']:.4f}"
            else:
                return "Parameters not available"
        except KeyError as e:
            # ✅ This will catch the 'mu' error and show which key is missing
            return f"Parameter key missing: {str(e)} for {distribution_type}"
        except Exception as e:
            return f"Error generating parameters: {str(e)}"

    def display_distribution_results(distribution_type, fit_result, param_text, data):
        """Display distribution results in optimized way"""
        
        # ✅ OPTIMIZED: Header with status indicator
        col_header, col_status = st.columns([3, 1])
        with col_header:
            st.markdown(f"### 📈 Selected Distribution: **{distribution_type.capitalize()}**")
        with col_status:
            # Quality indicator based on R²
            r2_value = fit_result['R2']
            if r2_value > 0.95:
                st.success("🟢 Excellent Fit")
            elif r2_value > 0.90:
                st.warning("🟡 Good Fit")
            else:
                st.error("🔴 Poor Fit")
        
        # ✅ OPTIMIZED: Compact parameter display
        st.markdown("#### 🔢 Fitted Parameters")
        st.code(param_text, language=None)
        
        # ✅ OPTIMIZED: Metrics in columns for better layout
        st.markdown("#### 📊 Fit Quality Metrics")
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            st.metric(
                label="R² Score", 
                value=f"{fit_result['R2']*100:.2f}%",
                help="Coefficient of determination (higher is better)"
            )
        with metric_col2:
            st.metric(
                label="MSE", 
                value=f"{fit_result['MSE']:.4f}",
                help="Mean Squared Error (lower is better)"
            )
        with metric_col3:
            st.metric(
                label="Mean Rel. Diff", 
                value=f"{fit_result['Mean relat diff']:.2f}%",
                help="Mean relative difference (lower is better)"
            )
        
        # ✅ OPTIMIZED: Percentile comparison in expandable section
        with st.expander("🎯 Percentile Comparison", expanded=True):
            
            # Calculate percentiles once
            pdf_percentiles = fit_result['fitted_percentiles']
            emp_percentiles = fit_result['empirical_percentiles']
            
            # ✅ OPTIMIZED: Side-by-side comparison table
            comparison_data = {
                "Percentile": ["1%", "50%", "99%"],
                "PDF Values": [f"{p:.2f}" for p in pdf_percentiles],
                "Sample Values": [f"{e:.2f}" for e in emp_percentiles],
                "Difference": [
                                f"{((p/e - 1)*100):+.1f}%" if e != 0 else "N/A (sample=0)" 
                                for p, e in zip(pdf_percentiles, emp_percentiles)
                            ]
            }
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(
                comparison_df, 
                use_container_width=True,
                hide_index=True
            )
            
            # ✅ OPTIMIZED: Visual difference indicator
            max_diff = max([abs((p/e - 1)*100) for p, e in zip(pdf_percentiles, emp_percentiles)])
            if max_diff < 5:
                st.success("✅ Excellent percentile agreement (< 5% difference)")
            elif max_diff < 10:
                st.warning("⚠️ Good percentile agreement (< 10% difference)")
            else:
                st.error("❌ Poor percentile agreement (> 10% difference)")


    # ✅ OPTIMIZED: Helper functions for clean separation of concerns

    def display_distribution_status(selected_dist, fit_result):
        """Display current distribution status with quality indicator"""
        
        # Status indicator based on fit quality
        if fit_result:
            r2_value = fit_result.get('R2', 0)
            if r2_value > 0.95:
                status_color = "🟢"
                status_text = "Excellent"
            elif r2_value > 0.90:
                status_color = "🟡"
                status_text = "Good"
            else:
                status_color = "🔴"
                status_text = "Poor"
            
            st.info(f"{status_color} **{selected_dist.capitalize()}** distribution ({status_text} fit: {r2_value*100:.1f}%)")
        else:
            st.info(f"📊 **{selected_dist.capitalize()}** distribution (No fit data)")

    def get_plot_configuration(model_df):
        """Get plot configuration with smart defaults and caching"""
        
        # ✅ OPTIMIZED: Initialize plot config in session state
        if "plot_config" not in st.session_state:
            st.session_state.plot_config = {
                "selected_class": int(model_df['Mean relat diff'].idxmin()),
                "N_bins": 30,
                "d": 0.0,
                "show_hist": True,
                "show_model_pdf": True,
                "show_model_cdf": False,
                "show_percentiles": True,
                "show_scatter": False
            }
        
        st.markdown("### 🎯 Class Selection")
        
        def find_best_class_CapgeminiLogic(model_df: pd.DataFrame) -> dict:
            
            FIT_P1, FIT_P50, FIT_P99 = 'percentile_1%', 'percentile_50%', 'percentile_99%'
            # Les colonnes empirical (échantillon/sample)
            EMP_P1, EMP_P50, EMP_P99 = 'percentile_1%_emp', 'percentile_50%_emp', 'percentile_99%_emp'
            
            calc_df = model_df.copy()

            # --- 2. Calcul des Différences Absolues ---
            
            # Différence Absolue pour 1% (P1)
            calc_df['AbsDiff_P1'] = np.abs(calc_df[FIT_P1] - calc_df[EMP_P1])
            
            # Différence Absolue pour 50% (P50 - la médiane)
            calc_df['AbsDiff_P50'] = np.abs(calc_df[FIT_P50] - calc_df[EMP_P50])
            
            # Différence Absolue pour 99% (P99)
            calc_df['AbsDiff_P99'] = np.abs(calc_df[FIT_P99] - calc_df[EMP_P99])

            # --- 3. Calcul des Sommes de Différences selon les Scénarios ---
            
            # Scénario 1: 1% et 50% (Critère de la queue inférieure)
            calc_df['SumDiff_1_50'] = calc_df['AbsDiff_P1'] + calc_df['AbsDiff_P50']
                        
            # Scénario 2: 50% et 99% (Critère de la queue supérieure)
            calc_df['SumDiff_50_99'] = calc_df['AbsDiff_P50'] + calc_df['AbsDiff_P99']
            
            # Scénario 3: Somme Globale (Critère Capgemini)
            calc_df['SumDiff_All'] = calc_df['AbsDiff_P1'] + calc_df['AbsDiff_P50'] + calc_df['AbsDiff_P99']

            # --- 4. Identification des Indices Minima ---
            
            # idxmin() retourne l'index de la ligne qui contient la valeur minimale
            index_best_1_50 = int(calc_df['SumDiff_1_50'].idxmin())
            index_best_50_99 = int(calc_df['SumDiff_50_99'].idxmin())
            index_best_1_50_99 = int(calc_df['SumDiff_All'].idxmin())

            #print(f"{calc_df.loc[:, ['AbsDiff_P1', 'AbsDiff_P50', 'AbsDiff_P99']]}")
            
            # L'indice le plus pertinent selon la logique globale (minimum des trois différences)
            bestClassIndexCapgemini = index_best_1_50_99 

            # --- 5. Retourner les résultats ---
            return {
                'index_best_1_50': index_best_1_50,
                'index_best_50_99': index_best_50_99,
                'index_best_1_50_99': index_best_1_50_99,
                'bestClassIndexCapgemini': bestClassIndexCapgemini
            }
                
        
        # ✅ OPTIMIZED: Class selection with smart indexing
        results_best_class=find_best_class_CapgeminiLogic(model_df)
        #print(f"#######################################################################\n Reuslts of best class selection {results_best_class}")
        try:
            best_class_idx = results_best_class['index_best_1_50_99']#int(model_df['Mean relat diff'].idxmin())
            #print(f"################################################################### \n best class idx = {best_class_idx}")
            current_selection = st.session_state.plot_config["selected_class"]
            
            # Find index in the list for selectbox
            class_options = model_df.index.tolist()
            try:
                default_idx = class_options.index(current_selection)
            except ValueError:
                default_idx = class_options.index(best_class_idx) if best_class_idx in class_options else 0
            
            selected_class = st.selectbox(
                "Select class index:",
                options=class_options,
                index=best_class_idx-4,#default_idx ,
                key="class_selector_optimized",
                help=f"Best class by Mean Rel. Diff: {best_class_idx}"
            )
            
            # ✅ OPTIMIZED: Only update if actually changed
            if selected_class != st.session_state.plot_config["selected_class"]:
                st.session_state.plot_config["selected_class"] = selected_class
                
        except Exception as e:
            st.error(f"Error in class selection: {e}")
            selected_class = model_df.index[0] if len(model_df) > 0 else 0
        
        # ✅ OPTIMIZED: Plot configuration in collapsible section
        with st.expander("🎨 Plot Configuration", expanded=False):
            
            col1, col2 = st.columns(2)
            
            with col1:
                N_bins = st.slider(
                    "Histogram bins", 
                    min_value=5, max_value=50, 
                    value=st.session_state.plot_config["N_bins"], 
                    step=5,
                    key="bins_slider"
                )
                
                d = st.number_input(
                    "d parameter", 
                    value=st.session_state.plot_config["d"], 
                    format="%.3f",
                    key="d_input"
                )
            
            with col2:
                show_hist = st.checkbox("Histogram", value=st.session_state.plot_config["show_hist"], key="hist_check")
                show_model_pdf = st.checkbox("PDF curve", value=st.session_state.plot_config["show_model_pdf"], key="pdf_check")
                show_model_cdf = st.checkbox("CDF curve", value=st.session_state.plot_config["show_model_cdf"], key="cdf_check")
                show_scatter = st.checkbox("Data points", value=st.session_state.plot_config["show_scatter"], key="scatter_check")
                show_percentiles = st.checkbox("Percentiles", value=st.session_state.plot_config["show_percentiles"], key="perc_check")
        
        # ✅ OPTIMIZED: Update config efficiently
        config_updates = {
            "selected_class": selected_class,
            "N_bins": N_bins,
            "d": d,
            "show_hist": show_hist,
            "show_model_pdf": show_model_pdf,
            "show_model_cdf": show_model_cdf,
            "show_percentiles": show_percentiles,
            "show_scatter": show_scatter
        }
        
        st.session_state.plot_config.update(config_updates)
        return st.session_state.plot_config

    def display_class_metrics(model_df, selected_class):
        """Display metrics for selected class efficiently"""
        
        st.markdown("### 📊 Class Metrics")
        
        try:
            row = model_df.loc[selected_class]
            
            # ✅ OPTIMIZED: Metrics in compact grid
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    "R² Score", 
                    f"{row.get('R2', 0)*100:.2f}%",
                    help="Coefficient of determination"
                )
                st.metric(
                    "MSE", 
                    f"{row.get('MSE', 0):.4f}",
                    help="Mean Squared Error"
                )
            
            with col2:
                st.metric(
                    "Mean Rel. Diff", 
                    f"{row.get('Mean relat diff', 0):.2f}%",
                    help="Mean relative difference"
                )
                
                # ✅ OPTIMIZED: Show rank info
                rank = model_df['Mean relat diff'].rank().loc[selected_class]
                total = len(model_df)
                st.metric(
                    "Rank", 
                    f"{int(rank)}/{total}",
                    help="Rank by Mean Relative Difference (lower is better)"
                )
            
            # ✅ OPTIMIZED: Distribution-specific parameters in expander
            with st.expander("🔧 Distribution Parameters", expanded=False):
                if 'slnx' in row and 'mulnx' in row:  # Lognormal
                    st.write(f"**σ (slnx):** {row.get('slnx', 0):.4f}")
                    st.write(f"**μ (mulnx):** {row.get('mulnx', 0):.4f}")
                
                st.write(f"**Class Index:** {selected_class}")
                
        except Exception as e:
            st.error(f"Error displaying metrics: {e}")

    def generate_optimized_plot(current_data, selected_dist, fit_result, model_df, plot_config):
        """Generate plot with optimized parameter handling"""
        
        st.markdown(f"### 📈 {selected_dist.capitalize()} Distribution Plot")
        
        if current_data is None:
            st.error("❌ No data available for plotting")
            return
        
        try:
            selected_class = plot_config["selected_class"]
            row = model_df.loc[selected_class]
            
            # ✅ OPTIMIZED: Common plot parameters
            plot_params = {
                "data": current_data,
                "N_bins": plot_config["N_bins"],
                "i_class": selected_class,
                "R2": row.get('R2', 0),
                "perso_title": f"{selected_dist.capitalize()} Distribution (Class {selected_class}) \n {st.session_state['selected_column']}",
                "show_hist": plot_config["show_hist"],
                "show_model_pdf": plot_config["show_model_pdf"],
                "show_model_cdf": plot_config["show_model_cdf"],
                "show_estimated_pdf": False,
                "show_estimated_cdf": False,
                "show_scatter": plot_config["show_scatter"]
            }
            
            # ✅ OPTIMIZED: Distribution-specific plotting with error handling
            plot_figure = generate_distribution_plot(selected_dist, fit_result, row, plot_params)
            
            if not plot_figure:
                st.warning("⚠️ Using lognormal fallback for plotting")
                generate_lognormal_fallback_plot(row, plot_params)
            
            # ✅ OPTIMIZED: Percentile analysis in separate section
            if plot_config["show_percentiles"]:
                display_percentile_analysis(current_data, selected_dist, fit_result, row, plot_config["d"])
            
            
        except Exception as e:
            st.error(f"❌ Error generating plot: {str(e)}")          
        
        return plot_figure
    def generate_distribution_plot(selected_dist, fit_result, row, plot_params):
        """Generate plot for specific distribution type"""
        
        try:
            if selected_dist == "lognormal":
                # ✅ FIX: Use row data for lognormal, not fit_result
                fig = plot_lognormal_streamlit(
                    d=plot_params.get("d", 0),
                    ulnx=row.get('mulnx', 0),  # ✅ From model_df row
                    slnx=row.get('slnx', 1),  # ✅ From model_df row
                    **plot_params
                )
                return fig
                
            elif selected_dist == "normal" and fit_result:
                # ✅ FIX: Use fit_result for normal
                fig=plot_normal_streamlit(
                    mu=fit_result.get('mu', 0),     # ✅ From fit_result
                    sigma=fit_result.get('sigma', 1), # ✅ From fit_result
                    **plot_params
                )
                return fig
                
            elif selected_dist == "beta" and fit_result:
                fig = plot_beta_streamlit(
                    alpha=fit_result.get('alpha', 1),
                    beta_param=fit_result.get('beta', 1),
                    **plot_params
                )
                return fig
                
            elif selected_dist == "weibull" and fit_result:
                fig = plot_weibull_streamlit(
                    beta_shape=fit_result.get('beta_shape', 1),
                    lambda_scale=fit_result.get('lambda_scale', 1),
                    **plot_params
                )
                return fig
                
            elif selected_dist == "gamma" and fit_result:
                fig = plot_gamma_streamlit(
                    k_shape=fit_result.get('k_shape', 1),
                    theta_scale=fit_result.get('theta_scale', 1),
                    **plot_params
                )
                return fig
                
            elif selected_dist == "exponential" and fit_result:
                fig = plot_exponential_streamlit(
                    lambda_inv=fit_result.get('lambda_inv', 1),
                    **plot_params
                )
                return fig
                
            else:
                return None
                
        except Exception as e:
            st.error(f"Error plotting {selected_dist}: {e}")
            return None

    def generate_lognormal_fallback_plot(row, plot_params):
        """Generate lognormal fallback plot"""
        try:
            plot_params["perso_title"] += " - Lognormal Fallback"
            fig = plot_lognormal_streamlit(
                d=0,
                ulnx=row.get('mulnx', 0),
                slnx=row.get('slnx', 1),
                **plot_params
            )
        except Exception as e:
            st.error(f"Even fallback plot failed: {e}")
        return fig

    def display_percentile_analysis(data, selected_dist, fit_result, row, d_param):
        """Display percentile analysis efficiently"""
        
        with st.expander("🎯 Detailed Percentile Analysis", expanded=False):
            
            percentiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
            empirical_percentiles = [np.percentile(data, p*100) for p in percentiles]
            
            # ✅ OPTIMIZED: Calculate model percentiles based on distribution
            model_percentiles = calculate_model_percentiles(
                percentiles, selected_dist, fit_result, row, d_param, data
            )
            
            # ✅ OPTIMIZED: Create comparison dataframe
            percentile_df = pd.DataFrame({
                "Percentile": [f"{p*100:.0f}%" for p in percentiles],
                "Model Value": [f"{m:.2f}" for m in model_percentiles],
                "Empirical Value": [f"{e:.2f}" for e in empirical_percentiles],
                "Abs. Difference": [f"{abs(m-e):.2f}" for m, e in zip(model_percentiles, empirical_percentiles)],
                "Rel. Difference": [f"{((m/e - 1)*100):+.1f}%" for m, e in zip(model_percentiles, empirical_percentiles)]
            })
            
            st.dataframe(percentile_df, use_container_width=True, hide_index=True)
            
            # ✅ OPTIMIZED: Summary statistics
            rel_diffs = [abs((m/e - 1)*100) for m, e in zip(model_percentiles, empirical_percentiles)]
            avg_rel_diff = np.mean(rel_diffs)
            max_rel_diff = np.max(rel_diffs)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg Rel. Diff", f"{avg_rel_diff:.1f}%")
            with col2:
                st.metric("Max Rel. Diff", f"{max_rel_diff:.1f}%")
            with col3:
                if avg_rel_diff < 5:
                    st.success("Excellent ✅")
                elif avg_rel_diff < 10:
                    st.warning("Good ⚠️")
                else:
                    st.error("Poor ❌")

    def calculate_model_percentiles(percentiles, selected_dist, fit_result, row, d_param, data):
        """Calculate model percentiles for given distribution"""
        
        try:
            if selected_dist == "lognormal":
                shape = row.get('slnx', 1)
                scale = np.exp(row.get('mulnx', 0))
                return [lognorm.ppf(p, s=shape, scale=scale, loc=d_param) for p in percentiles]
            
            elif selected_dist == "normal" and fit_result:
                mu = fit_result.get('mu', 0)
                sigma = fit_result.get('sigma', 1)
                return [norm.ppf(p, loc=mu, scale=sigma) for p in percentiles]
            
            elif selected_dist == "beta" and fit_result:
                alpha = fit_result.get('alpha', 1)
                beta_param = fit_result.get('beta', 1)
                data_min, data_max = min(data), max(data)
                return [beta.ppf(p, a=alpha, b=beta_param) * (data_max - data_min) + data_min for p in percentiles]
            
            elif selected_dist == "weibull" and fit_result:
                beta_shape = fit_result.get('beta_shape', 1)
                lambda_scale = fit_result.get('lambda_scale', 1)
                return [weibull_min.ppf(p, c=beta_shape, scale=lambda_scale) for p in percentiles]
            
            elif selected_dist == "gamma" and fit_result:
                k_shape = fit_result.get('k_shape', 1)
                theta_scale = fit_result.get('theta_scale', 1)
                return [gamma.ppf(p, a=k_shape, scale=theta_scale) for p in percentiles]
            
            elif selected_dist == "exponential" and fit_result:
                lambda_inv = fit_result.get('lambda_inv', 1)
                return [expon.ppf(p, scale=lambda_inv) for p in percentiles]
            
            else:
                # Fallback to empirical percentiles
                return [np.percentile(data, p*100) for p in percentiles]
                
        except Exception as e:
            st.warning(f"Error calculating {selected_dist} percentiles: {e}")
            return [np.percentile(data, p*100) for p in percentiles]


    #------------------------
    initialize_session_state()

    global N_data, data_min, data_max, d, data

    # ✅ FIX: Use session state data if available, otherwise use defaults
    if "values" in st.session_state and st.session_state["values"] is not None:
        data = st.session_state["values"]
        N_data = len(data)
        data_min = min(data)
        data_max = max(data)
        
        # ✅ GENERATE SUMMARY WITH USER DATA
        if "model_df" not in st.session_state or st.session_state.get("data_changed", False):
            with st.spinner("Generating model summary..."):
                summary_df = run_lognormal_analysis_parallel(data, 0, nb_classes,None)
                model_df = summary_df.iloc[2:]
                st.session_state["model_df"] = model_df
                st.session_state["data_changed"] = False
        else:
            model_df = st.session_state["model_df"]
            
    elif data_param is not None:
        data = data_param
        N_data = len(data)
        data_min = min(data)
        data_max = max(data)
        
        # Generate summary with provided data
        summary_df = run_lognormal_analysis_parallel(data, 0, nb_classes,None)
        model_df = summary_df.iloc[2:]
        st.session_state["model_df"] = model_df
        
    else:
        # Default values when no data is loaded - use hardcoded data
        data0 = [40000, 40000, 80000, 120000, 120000, 160000, 160000, 200000, 240000, 280000,
                320000, 400000, 480000, 480000, 600000, 640000, 680000, 720000, 840000,
                960000, 1000000, 1000000, 1160000, 1240000, 1400000, 1400000, 1400000,
                1400000, 1520000, 1560000, 1600000, 1640000, 1680000, 1680000, 1760000,
                1760000, 2080000, 2240000, 2320000, 2400000, 2480000, 2600000, 2760000,
                2840000, 2880000, 3040000, 3120000, 3200000, 3240000, 3240000, 3280000,
                3360000, 3360000, 3360000, 3360000, 3400000, 3640000, 3680000, 3800000,
                3800000, 3880000, 4000000, 4080000, 4120000, 4360000, 4360000, 4600000,
                4800000, 5040000, 5280000, 5480000, 5640000, 5920000, 6160000, 6200000,
                6240000, 6240000, 6480000, 6560000, 6800000, 7080000, 7280000, 7280000,
                7280000, 7320000, 8160000, 8400000, 8600000, 8640000, 8920000, 8960000,
                9360000, 9400000, 9440000, 9480000, 9520000, 9600000, 9880000, 10360000,
                10600000, 10640000, 11280000, 11880000, 11920000, 12120000, 12200000,
                12400000, 12840000, 13040000, 13400000, 13440000, 13680000, 13800000,
                14000000, 14160000, 14880000, 15000000, 15000000, 15760000, 16440000,
                17200000, 17440000, 17880000, 18760000, 20400000, 40840000]
        
        data = data0
        N_data = len(data)
        data_min = min(data)
        data_max = max(data)
        
        # Generate default summary
        if "model_df" not in st.session_state:
            summary_df = run_lognormal_analysis_parallel(data, 0, nb_classes,None)
            model_df = summary_df.iloc[2:]
            st.session_state["model_df"] = model_df
        else:
            model_df = st.session_state["model_df"]

    d = 0
    # Store model data in session state
    if "model_df" not in st.session_state:
        st.session_state["model_df"] = df
    if "data" not in st.session_state:
        st.session_state.data = None
    if "col_name" not in st.session_state:
        st.session_state.col_name = "Default Data"
        # Initialize session state for Documentation tab
    if "help_selected" not in st.session_state:
        st.session_state.help_selected = "Introduction"
    
    if "distribution_subpage" not in st.session_state:
        st.session_state.distribution_subpage = None

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Sample data", 
        "Model decision", 
        "Plot", 
        "Summary",
        "Documentation and Help",
        "About"
    ])
    if st.session_state.data_processed and st.session_state.needs_model_recalc :
        calculate_model_summary(st.session_state.raw_data, nb_classes,mrd_threshold)
#==========================================================================
    # TAB 1: SAMPLE DATA
#==========================================================================
    with tab1:
        initialize_session_state()
        
        col1, col2, col3 = st.columns([1.2, 1.5, 1.3])

        with col1:
            st.subheader("Import section")
            uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx"], key="file_uploader")
            selected_column = None

            if uploaded_file:
                try:
                    df_upload = pd.read_excel(uploaded_file)
                    column_options = df_upload.columns.tolist()
                    selected_column = st.selectbox("Select column to analyze", column_options, key="column_selector")
                except Exception as e:
                    st.error(f"Error reading file: {e}")

            # ✅ RESTORED: Analyze button
            analyze_clicked = st.button("🔍 Analyze", disabled=(uploaded_file is None or selected_column is None))

        # ✅ SMART: Check for data changes or manual analysis trigger
        data_changed = check_data_changes(uploaded_file, selected_column)
        should_process = data_changed or analyze_clicked
        
        if uploaded_file and selected_column and should_process:
            # Process data (only if changed or manually triggered)
            current_data = process_data(uploaded_file, selected_column)
            
            if current_data is not None:
            # ✅ NEW: Check sample size before proceeding
                size_check = check_sample_size_and_get_percentiles(current_data, min_size=30)
                
                if size_check is not None:
                    # Sample is too small - show warning and percentiles only
                    st.session_state['sample_too_small'] = True
                    st.session_state['empirical_percentiles_only'] = size_check
                    
                    st.error(f"⚠️ {size_check['warning']}")
                    st.warning("🚫 **Modeling is disabled.** Please use the empirical percentiles provided below.")
                    
                    # Display empirical percentiles in a nice table
                    percentile_df = pd.DataFrame({
                        'Percentile': [f"{p*100:.0f}%" for p in size_check['percentiles']],
                        'Value': [f"{v:.2f}" for v in size_check['values']]
                    })
                    
                    st.markdown("### 📊 Empirical Percentiles (Direct from Sample)")
                    st.dataframe(percentile_df, use_container_width=True, hide_index=True)
                    
                    # Provide download option
                    csv = percentile_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Percentiles as CSV",
                        data=csv,
                        file_name=f'empirical_percentiles_{selected_column}.csv',
                        mime='text/csv',
                    )
                    
                else:
                    # Sample size is adequate - proceed normally
                    st.session_state['sample_too_small'] = False
                    st.session_state['empirical_percentiles_only'] = None
                    
                    data_series = pd.Series(current_data)
                    values = current_data

                    if analyze_clicked:
                        st.success(f"✅ Data successfully analyzed! Sample size: {len(current_data)}")


        # ✅ DISPLAY: Show data and stats if available (from current analysis or session state)
        if st.session_state.get("data_processed", False) and st.session_state.get("raw_data") is not None:
            current_data = st.session_state["raw_data"]
            data_series = pd.Series(current_data)
            
            with col2:
                st.markdown("### 📄 Imported Data")
                if st.session_state.get("selected_column"):
                    st.markdown(f"**Selected Column:** `{st.session_state['selected_column']}`")
                st.dataframe(pd.DataFrame(data_series).reset_index().rename(columns={"index": "Row", 0: "Value"}), use_container_width=True)

            with col3:
                st.markdown("### 📈 Statistics")
                stats2 = {
                    "mean": data_series.mean(),
                    "median": data_series.median(),
                    "std dev": data_series.std(),
                    "min": data_series.min(),
                    "max": data_series.max(),
                    "skewness": data_series.skew(),
                    "kurtosis": data_series.kurtosis(),
                    "1%": data_series.quantile(0.01),
                    "25%": data_series.quantile(0.25),
                    "50%": data_series.quantile(0.5),
                    "75%": data_series.quantile(0.75),
                    "99%": data_series.quantile(0.99),
                    "count": data_series.count()
                }
                st.table(pd.DataFrame(stats2.items(), columns=["Metric", "Value"]).round(4))

            # ✅ OPTIMIZED: Distribution analysis - runs automatically on data change or manual trigger
            if should_process or not st.session_state.get("distribution_analysis_done", False):
                st.subheader("Best-fit distribution analysis")
                
                with st.spinner("Fitting distributions..."):
                    def fit_distribution(data, dist_name, dist_obj):
                        from concurrent.futures import ThreadPoolExecutor, as_completed
                        
                        try:
                            params = dist_obj.fit(data)
                            loglik = np.sum(dist_obj.logpdf(data, *params))
                            k = len(params)
                            n = len(data)
                            aic = 2 * k - 2 * loglik
                            bic = k * np.log(n) - 2 * loglik

                            # Compute RMSE between histogram and fitted PDF
                            hist_y, bin_edges = np.histogram(data, bins='auto', density=True)
                            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                            fitted_pdf = dist_obj.pdf(bin_centers, *params)
                            rmse = np.sqrt(np.mean((hist_y - fitted_pdf) ** 2))

                            return {
                                "Distribution": dist_name,
                                "AIC": aic,
                                "BIC": bic,
                                "LogLik": loglik,
                                "RMSE": rmse
                            }
                        except Exception as e:
                            print(f"Failed to fit {dist_name}: {e}")
                            return {
                                "Distribution": dist_name,
                                "AIC": np.inf,
                                "BIC": np.inf,
                                "LogLik": -np.inf,
                                "RMSE": np.inf
                            }


                    from concurrent.futures import ThreadPoolExecutor, as_completed

                    def fit_distribution_parallel(data, distributions, max_workers=4):
                        """Parallel distribution fitting"""
                        #print( "############################################################################################# \n parallel best fit dist suggestion engaged")
                        results = []
                        
                        with ThreadPoolExecutor(max_workers=max_workers) as executor:
                            # Submit all tasks
                            future_to_dist = {
                                executor.submit(fit_distribution, data, name, dist): name 
                                for name, dist in distributions.items()
                            }
                            
                            # Collect results as they complete
                            for future in as_completed(future_to_dist):
                                dist_name = future_to_dist[future]
                                try:
                                    result = future.result()
                                    results.append(result)
                                except Exception as e:
                                    st.warning(f"Failed to fit {dist_name}: {e}")
                                    results.append({
                                        "Distribution": dist_name,
                                        "AIC": np.inf,
                                        "BIC": np.inf,
                                        "LogLik": -np.inf,
                                        "RMSE": np.inf
                                    })
                        
                        return results
                    distributions = {
                        "normal": stats.norm,
                        "lognormal": stats.lognorm,
                        "beta": stats.beta,
                        "weibull": stats.weibull_min,
                        "gamma": stats.gamma,
                        "exponential": stats.expon,
                        "uniform": stats.uniform,
                        "triangular": stats.triang,
                        "logistic": stats.logistic,
                        "pareto": stats.pareto,
                        "student_t": stats.t,
                        "gumbel": stats.gumbel_r,
                    }
                    
                    results = fit_distribution_parallel(current_data, distributions, max_workers=4)
                    results_df = pd.DataFrame(results).sort_values("AIC")

                    # Pick best fit (lowest AIC)
                    best_dist = results_df.iloc[0]["Distribution"]
                    st.session_state["best_distribution"] = best_dist
                    best_aic = results_df.iloc[0]["AIC"]

                    # Show success message
                    st.success(f"📈 Based on AIC, the best fitting distribution is: **{best_dist}** (AIC: {best_aic:.2f})")

                    # Mark analysis as complete
                    st.session_state["distribution_analysis_done"] = True

                    # Expander section
                    with st.expander("Details of the distribution selection"):
                        st.markdown("Theoretical distribution best fits your data.")
                        st.dataframe(results_df.reset_index(drop=True))
        
        elif uploaded_file is None:
            st.info("📁 Please upload an Excel file to begin analysis.")
        elif selected_column is None:
            st.info("📋 Please select a column to analyze.")

#==========================================================================
# TAB 2: MODEL DECISION
#==========================================================================

    with tab2:
        st.subheader("Best distribution based on sample data")
        
        if st.session_state.get('sample_too_small', False):
            st.error("🚫 **Modeling is not available for this dataset.**")
            st.warning(f"⚠️ Sample size is below the minimum threshold of 30 elements.")
            
            # Show the empirical percentiles again
            if st.session_state.get('empirical_percentiles_only') is not None:
                size_check = st.session_state['empirical_percentiles_only']
                percentile_df = pd.DataFrame({
                    'Percentile': [f"{p*100:.0f}%" for p in size_check['percentiles']],
                    'Value': [f"{v:.2f}" for v in size_check['values']]
                })
                
                st.markdown("### 📊 Use These Empirical Percentiles Instead")
                st.dataframe(percentile_df, use_container_width=True, hide_index=True)

                csv = percentile_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Percentiles as CSV",
                    data=csv,
                    file_name=f'empirical_percentiles.csv',
                    mime='text/csv',
                    )
            

        # ✅ Check for data availability using new state management
        if not st.session_state.get("data_processed", False) or st.session_state.get("raw_data") is None:
            st.warning("⚠️ No data available. Please upload and analyze data in the Sample Data tab.")
            st.stop()
        
        current_data = st.session_state["raw_data"]
        
        #lois estimées
        fallback_status = st.session_state.get('fallback_status', None)

        col1, col2 = st.columns([1, 2])

        if fallback_status and fallback_status['use_fallback']:
            # Display fallback warning and results
            st.error(f"🚨 **Modeling Quality Alert**")
            st.warning(f"All {len(st.session_state['model_df'])} modeled classes have Mean Relative Difference > {fallback_status['threshold']}%")
            st.info(f"✅ **Using fallback method:** Direct parameter estimation (Method of Moments)")
            
            fallback_result = fallback_status['result']
            
            # Display fallback results
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("### 📊 Estimation Method")
                st.write("**Method:** Method of Moments")
                st.write("**Note:** No class modeling used")
                
            with col2:
                st.markdown("### 🔢 Estimated Parameters")
                param_text = f"σ (slnx): {fallback_result['slnx']:.4f}, μ (mulnx): {fallback_result['mulnx']:.4f}"
                st.code(param_text, language=None)
                
                st.markdown("### 📊 Fit Quality Metrics")
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                with metric_col1:
                    st.metric("R² Score", "N/A", help="Not applicable for estimation method")
                with metric_col2:
                    st.metric("MSE", f"{fallback_result['MSE']:.4f}")
                with metric_col3:
                    st.metric("Mean Rel. Diff", f"{fallback_result['Mean relat diff']:.2f}%")
                
                # Percentile comparison
                with st.expander("🎯 Percentile Comparison", expanded=True):
                    pdf_percentiles = fallback_result['fitted_percentiles']
                    emp_percentiles = fallback_result['empirical_percentiles']
                    
                    comparison_data = {
                        "Percentile": ["1%", "50%", "99%"],
                        "Estimated Values": [f"{p:.2f}" for p in pdf_percentiles],
                        "Sample Values": [f"{e:.2f}" for e in emp_percentiles],
                        "Difference": [f"{((p/e - 1)*100):+.1f}%" for p, e in zip(pdf_percentiles, emp_percentiles)]
                    }
                    
                    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)
            
            # Store fallback result for use in other tabs
            st.session_state['current_fit_result'] = fallback_result
            st.session_state['using_fallback'] = True
            
        else:
            # Normal flow - use class-based modeling
            st.session_state['using_fallback'] = False
        
            #else condition for fallback is here #################################################################################""
            with col1:
                # Distribution options
                dist_options = ["lognormal", "normal", "beta", "weibull", "gamma", "exponential"]
                default_dist = st.session_state.get("best_distribution", "lognormal")
                
                # Ensure default_dist is in the options list
                if default_dist not in dist_options:
                    default_dist = "lognormal"
                
                # ✅ Track distribution changes efficiently
                selected_dist = st.radio(
                    "Choose a distribution model", 
                    dist_options,
                    index=dist_options.index(default_dist),
                    key="distribution_selector"
                )
                
                # ✅ Only trigger recalculation when distribution actually changes
                distribution_changed = selected_dist != st.session_state.get("selected_distribution", None)
                if distribution_changed:
                    st.session_state["selected_distribution"] = selected_dist
                    st.session_state["needs_fit_recalc"] = True

            with col2:
                # ✅ Initialize variables to avoid UnboundLocalError
                param_text = "Parameters not available"
                
                # ✅ Use smart calculation function
                fit_result = calculate_distribution_fit(current_data, selected_dist, nb_classes)
                
                if fit_result is None:
                    st.error(f"❌ Failed to calculate {selected_dist} distribution fit.")
                    st.stop()
                
                try:
                    # ✅ Generate parameter text based on distribution type
                    param_text = generate_parameter_text(selected_dist, fit_result)
                    
                    # ✅ Display results header with status indicator
                    col_header, col_status = st.columns([3, 1])
                    with col_header:
                        st.markdown(f"### 📈 Selected Distribution: **{selected_dist.capitalize()}**")
                    with col_status:
                        # Quality indicator based on R²
                        r2_value = fit_result['R2']
                        if r2_value > 0.95:
                            st.success("🟢 Excellent Fit")
                        elif r2_value > 0.90:
                            st.warning("🟡 Good Fit")
                        else:
                            st.error("🔴 Poor Fit")
                    
                    # ✅ Compact parameter display
                    st.markdown("#### 🔢 Fitted Parameters")
                    st.code(param_text, language=None)
                    
                    # ✅ Metrics in columns for better layout
                    st.markdown("#### 📊 Fit Quality Metrics")
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    
                    with metric_col1:
                        st.metric(
                            label="R² Score", 
                            value=f"{fit_result['R2']*100:.2f}%",
                            help="Coefficient of determination (higher is better)"
                        )
                    with metric_col2:
                        st.metric(
                            label="MSE", 
                            value=f"{fit_result['MSE']:.4f}",
                            help="Mean Squared Error (lower is better)"
                        )
                    with metric_col3:
                        st.metric(
                            label="Mean Rel. Diff", 
                            value=f"{fit_result['Mean relat diff']:.2f}%",
                            help="Mean relative difference (lower is better)"
                        )
                    
                    # ✅ Percentile comparison in expandable section
                    with st.expander("🎯 Percentile Comparison", expanded=True):
                        
                        # Calculate percentiles once
                        pdf_percentiles = fit_result['fitted_percentiles']
                        emp_percentiles = fit_result['empirical_percentiles']
                        
                        # ✅ Side-by-side comparison table
                        comparison_data = {
                            "Percentile": ["1%", "50%", "99%"],
                            "PDF Values": [f"{p:.2f}" for p in pdf_percentiles],
                            "Sample Values": [f"{e:.2f}" for e in emp_percentiles],
                            "Difference": [f"{((p/e - 1)*100):+.1f}%" for p, e in zip(pdf_percentiles, emp_percentiles)]
                        }
                        
                        comparison_df = pd.DataFrame(comparison_data)
                        st.dataframe(
                            comparison_df, 
                            use_container_width=True,
                            hide_index=True
                        )
                        
                        # ✅ Visual difference indicator
                        with np.errstate(divide='ignore', invalid='ignore'):
                            diffs = [abs((p/e - 1)*100) if e != 0 else 0 for p, e in zip(pdf_percentiles, emp_percentiles)]
                            max_diff = max(diffs) if diffs else 0

                        if max_diff < 5:
                            st.success("✅ Excellent percentile agreement (< 5% difference)")
                        elif max_diff < 10:
                            st.warning("⚠️ Good percentile agreement (< 10% difference)")
                        else:
                            st.error("❌ Poor percentile agreement (> 10% difference)")
                            
                except Exception as e:
                    st.error(f"❌ Error displaying results for {selected_dist}: {str(e)}")
                    
                    # ✅ Detailed error info in expander - param_text is now always defined

                        
                        # Show fit_result content
                    if fit_result:
                            st.write("**Fit result content:**")
                            for key, value in fit_result.items():
                                if isinstance(value, (int, float)):
                                    st.write(f"  {key}: {value}")
                                elif isinstance(value, (list, np.ndarray)):
                                    st.write(f"  {key}: {list(value) if hasattr(value, '__iter__') else value}")
                                else:
                                    st.write(f"  {key}: {type(value)} - {str(value)[:100]}...")          
#===========================================================
# TAB 3: PLOT
#==========================================================================
    with tab3:
        st.subheader("Model Visualization")
        
        # ✅ Check if sample is too small (existing check)
        if st.session_state.get('sample_too_small', False):
            st.error("🚫 **Plotting is not available - sample size too small for modeling.**")
            st.info("📊 Please refer to the empirical percentiles in the 'Sample Data' or 'Model Decision' tabs.")
        
        else:
            # ✅ Check for data and model availability
            if not st.session_state.get("data_processed", False):
                st.warning("⚠️ No data available. Please upload and analyze data in the Sample Data tab.")
            
            elif not st.session_state.get("model_calculated", False):
                st.warning("⚠️ No model data available. Please complete the analysis in previous tabs.")
            
            else:
                # Get data from session state
                current_data = st.session_state["raw_data"]
                model_df = st.session_state["model_df"]
                
                # ✅ NEW: Check if fallback was triggered
                using_fallback = st.session_state.get('using_fallback', False)
                fallback_status = st.session_state.get('fallback_status', None)
                
                # ============================================================
                # DISPLAY FALLBACK WARNING BANNER
                # ============================================================
                if using_fallback and fallback_status:
                    st.warning(
                        f"⚠️ **Fallback Mode Active:** All {len(model_df)} classes had MRD > {fallback_status['threshold']}%. "
                        f"Using estimation method (Method of Moments)."
                    )
                    
                    # Show comparison metrics
                    with st.expander("📊 Why Fallback Was Triggered"):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("MRD Threshold", f"{fallback_status['threshold']}%")
                        
                        with col2:
                            best_class_mrd = model_df['Mean relat diff'].min()
                            st.metric("Best Class MRD", f"{best_class_mrd:.2f}%",
                                    delta=f"{best_class_mrd - fallback_status['threshold']:.1f}%",
                                    delta_color="inverse")
                        
                        with col3:
                            fallback_mrd = st.session_state.get('current_fit_result', {}).get('Mean relat diff', 0)
                            st.metric("Fallback MRD", f"{fallback_mrd:.2f}%",
                                    delta=f"{fallback_mrd - best_class_mrd:.1f}%",
                                    delta_color="inverse")
                
                # ============================================================
                # CREATE TWO-COLUMN LAYOUT
                # ============================================================
                left_col, right_col = st.columns([1, 2])
                
                # ============================================================
                # LEFT COLUMN: CONTROLS AND METRICS
                # ============================================================
                with left_col:
                    # Distribution info with status
                    selected_dist = st.session_state.get("selected_distribution", "lognormal")
                    fit_result = st.session_state.get("current_fit_result", None)
                    
                    # ✅ NEW: Different display for fallback vs normal
                    if using_fallback:
                        st.markdown("### 🔄 Estimation Method")
                        st.info("**Method of Moments**")
                        st.write("Direct parameter estimation from sample statistics")
                        st.write(f"**Distribution:** {selected_dist.capitalize()}")
                        
                        # Show why class modeling failed
                        with st.expander("❌ Class Modeling Failed"):
                            st.write(f"**Total classes tested:** {len(model_df)}")
                            st.write(f"**Best MRD achieved:** {model_df['Mean relat diff'].min():.2f}%")
                            st.write(f"**Threshold:** {fallback_status['threshold']}%")
                            st.error(f"All classes exceeded threshold by {model_df['Mean relat diff'].min() - fallback_status['threshold']:.1f}%")
                    
                    else:
                        # Normal distribution status display
                        display_distribution_status(selected_dist, fit_result)
                    
                    # ============================================================
                    # PLOT CONFIGURATION
                    # ============================================================
                    st.markdown("### 🎨 Plot Configuration")
                    
                    if using_fallback:
                        # ✅ NEW: Simplified configuration for fallback (no class selection)
                        st.info("Using estimation parameters (no class selection available)")
                        
                        with st.expander("⚙️ Plot Settings", expanded=False):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                N_bins = st.slider("Histogram bins", min_value=5, max_value=50, 
                                                value=30, step=5, key="fallback_bins")
                                d = st.number_input("d parameter", value=0.0, format="%.3f", 
                                                key="fallback_d")
                            
                            with col2:
                                show_hist = st.checkbox("Histogram", value=True, key="fallback_hist")
                                show_model_pdf = st.checkbox("PDF curve", value=True, key="fallback_pdf")
                                show_model_cdf = st.checkbox("CDF curve", value=False, key="fallback_cdf")
                                show_scatter = st.checkbox("Data points", value=False, key="fallback_scatter")
                        
                        # Store in a simple dict (not using get_plot_configuration)
                        plot_config = {
                            "N_bins": N_bins,
                            "d": d,
                            "show_hist": show_hist,
                            "show_model_pdf": show_model_pdf,
                            "show_model_cdf": show_model_cdf,
                            "show_scatter": show_scatter
                        }
                    
                    else:
                        # Normal class selection and configuration
                        plot_config = get_plot_configuration(model_df)
                    
                    # ============================================================
                    # DISPLAY METRICS
                    # ============================================================
                    st.markdown("### 📊 Model Metrics")
                    
                    if using_fallback:
                        # ✅ NEW: Display fallback metrics
                        fallback_result = st.session_state.get('current_fit_result', {})
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("Method", "Estimation")
                            st.metric("MSE", f"{fallback_result.get('MSE', 0):.4f}",
                                    help="Mean Squared Error")
                        
                        with col2:
                            st.metric("R² Score", "N/A",
                                    help="Not applicable for estimation method")
                            st.metric("Mean Rel. Diff", f"{fallback_result.get('Mean relat diff', 0):.2f}%",
                                    help="Mean relative difference")
                        
                        # Distribution parameters
                        with st.expander("🔧 Distribution Parameters", expanded=True):
                            if selected_dist == "lognormal":
                                st.write(f"**σ (slnx):** {fallback_result.get('slnx', 0):.4f}")
                                st.write(f"**μ (mulnx):** {fallback_result.get('mulnx', 0):.4f}")
                            # Add other distributions as needed
                        
                        # Quality assessment
                        st.markdown("#### ✅ Quality Assessment")
                        mrd = fallback_result.get('Mean relat diff', 0)
                        
                        if mrd < 15:
                            st.success("🟢 Good fit - Acceptable for use")
                        elif mrd < 25:
                            st.warning("🟡 Moderate fit - Use with caution")
                        else:
                            st.error("🔴 Poor fit - Consider using empirical percentiles")
                    
                    else:
                        # Normal class metrics display
                        display_class_metrics(model_df, plot_config['selected_class'])
                
                # ============================================================
                # RIGHT COLUMN: PLOT DISPLAY
                # ============================================================
                with right_col:
                    # ✅ FIX: Initialize plot_figure variable
                    plot_figure = None
                    
                    if using_fallback:
                        st.markdown(f"### 📈 {selected_dist.capitalize()} Distribution Plot (Estimation Method)")
                        
                        fallback_result = st.session_state.get('current_fit_result', {})
                        
                        try:
                            # Prepare plot parameters
                            plot_params = {
                                "data": current_data,
                                "N_bins": plot_config["N_bins"],
                                "i_class": "Estimation",
                                "d": plot_config["d"],
                                "R2": 0,
                                "perso_title": f"{selected_dist.capitalize()} Distribution (Estimation Method)\n{st.session_state.get('selected_column', 'Data')}",
                                "show_hist": plot_config["show_hist"],
                                "show_model_pdf": plot_config["show_model_pdf"],
                                "show_model_cdf": plot_config["show_model_cdf"],
                                "show_estimated_pdf": False,
                                "show_estimated_cdf": False,
                                "show_scatter": plot_config["show_scatter"]
                            }
                            
                            # ✅ FIX: Capture the returned figure
                            if selected_dist == "lognormal":
                                plot_figure = plot_lognormal_streamlit(
                                    ulnx=fallback_result.get('mulnx', 0),
                                    slnx=fallback_result.get('slnx', 1),
                                    **plot_params
                                )
                            
                            elif selected_dist == "normal":
                                if 'mu' in fallback_result:
                                    mu = fallback_result['mu']
                                    sigma = fallback_result['sigma']
                                else:
                                    mu = np.mean(current_data)
                                    sigma = np.std(current_data, ddof=1)
                                
                                plot_figure = plot_normal_streamlit(
                                    mu=mu,
                                    sigma=sigma,
                                    **plot_params
                                )
                            
                            else:
                                st.warning(f"⚠️ Plotting not yet implemented for {selected_dist} with fallback method.")
                                st.info("Using lognormal as default...")
                                
                                plot_figure = plot_lognormal_streamlit(
                                    ulnx=fallback_result.get('mulnx', 0),
                                    slnx=fallback_result.get('slnx', 1),
                                    **plot_params
                                )
                            
                            # Display percentile comparison table
                            st.markdown("### 🎯 Percentile Comparison")
                            
                            pdf_percentiles = fallback_result.get('fitted_percentiles', [0, 0, 0])
                            emp_percentiles = fallback_result.get('empirical_percentiles', [0, 0, 0])
                            rel_diffs = fallback_result.get('relative_diff', [0, 0, 0])
                            
                            comparison_data = {
                                "Percentile": ["1%", "50%", "99%"],
                                "Estimated": [f"{p:,.2f}" for p in pdf_percentiles],
                                "Sample": [f"{e:,.2f}" for e in emp_percentiles],
                                "Abs. Diff": [f"{abs(p-e):,.2f}" for p, e in zip(pdf_percentiles, emp_percentiles)],
                                "Rel. Diff": [f"{rd:+.1f}%" for rd in rel_diffs]
                            }
                            
                            comparison_df = pd.DataFrame(comparison_data)
                            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
                            
                            # Visual quality indicator
                            avg_abs_rel_diff = np.mean(np.abs(rel_diffs))
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Avg Abs Rel. Diff", f"{avg_abs_rel_diff:.1f}%")
                            with col2:
                                st.metric("Max Abs Rel. Diff", f"{max(np.abs(rel_diffs)):.1f}%")
                            with col3:
                                if avg_abs_rel_diff < 10:
                                    st.success("Excellent ✅")
                                elif avg_abs_rel_diff < 20:
                                    st.warning("Good ⚠️")
                                else:
                                    st.error("Poor ❌")
                        
                        except Exception as e:
                            st.error(f"❌ Error generating fallback plot: {str(e)}")
                    
                    else:
                        # ✅ FIX: Capture the returned figure from normal plotting
                        plot_figure = generate_optimized_plot(
                            current_data, 
                            selected_dist, 
                            fit_result, 
                            model_df, 
                            plot_config
                        )
                    
                    # ============================================================
                    # DOWNLOAD BUTTON (for both modes)
                    # ============================================================
                    st.markdown("---")
                    st.markdown("### 📥 Download Plot")
                    
                    import io
                    import re
                    
                    if plot_figure is not None:
                        # Generate filename
                        column_name = st.session_state.get('selected_column', 'data')
                        if using_fallback:
                            filename = f"plot_{column_name}_estimation.png"
                        else:
                            selected_class = plot_config.get('selected_class', 'unknown')
                            filename = f"plot_{column_name}_class{selected_class}.png"
                        
                        # Clean filename
                        filename = re.sub(r'[^\w\-_\.]', '_', filename)
                        
                        # Create buffer and save figure
                        buf = io.BytesIO()
                        plot_figure.savefig(buf, format='png', dpi=300, bbox_inches='tight')
                        buf.seek(0)
                        
                        # Download button
                        st.download_button(
                            label="📥 Download Plot as PNG",
                            data=buf,
                            file_name=filename,
                            mime="image/png",
                            help="Download the plot as high-quality PNG image (300 DPI)",
                            use_container_width=True
                        )
                    else:
                        st.info("No plot available to download.")


#==========================================================================
# TAB 4: SUMMARY
#==========================================================================
    with tab4:
        st.subheader("Summary")
        
        # Add this import at the top of your file
        import plotly.graph_objects as go
        
        if st.session_state.get('sample_too_small', False):
            st.error("🚫 **Summary is not available - sample size too small for modeling.**")
            
            # Show basic summary instead
            if st.session_state.get('empirical_percentiles_only') is not None:
                size_check = st.session_state['empirical_percentiles_only']
                
                st.markdown("### 📋 Sample Summary")
                st.write(f"**Sample Size:** {size_check['sample_size']}")
                st.write(f"**Minimum Required:** {size_check['min_required']}")
                
                percentile_df = pd.DataFrame({
                    'Percentile': [f"{p*100:.0f}%" for p in size_check['percentiles']],
                    'Value': [f"{v:.2f}" for v in size_check['values']]
                })
                
                st.dataframe(percentile_df, use_container_width=True, hide_index=True)
            
            
        # Define radar chart function
        def create_radar_chart(df, selected_classes=None, metrics=['R2', 'MSE', 'Mean relat diff']):
            """
            Create a radar chart comparing metrics across selected classes
            
            Parameters:
            df (DataFrame): The dataframe containing the metrics
            selected_classes (list): List of class indices to include (default: top 5 by R2)
            metrics (list): List of metrics to compare
            
            Returns:
            plotly.graph_objects.Figure: The radar chart
            """
            # If no classes specified, use top 5 by R2
            if selected_classes is None:
                selected_classes = df['R2'].sort_values(ascending=False).head(5).index.tolist()
            
            # Normalize metrics to 0-1 scale for fair comparison
            normalized_df = pd.DataFrame(index=df.index)
            
            for metric in metrics:
                if metric == 'R2':  # R2 is better when higher
                    normalized_df[metric] = (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
                else:  # MSE and Mean relat diff are better when lower
                    normalized_df[metric] = 1 - (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
            
            # Create radar chart
            fig = go.Figure()
            
            for class_idx in selected_classes:
                values = normalized_df.loc[class_idx, metrics].tolist()
                # Add first value again to close the loop
                values.append(values[0])
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=metrics + [metrics[0]],  # Add first metric again to close the loop
                    fill='toself',
                    name=f'Class {class_idx}'
                ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )
                ),
                title="Model Performance Comparison",
                showlegend=True
            )
            
            return fig
        
        # Get model data from session state
        model_df = st.session_state.get("model_df", df)
        
        # Safety check for model data
        if model_df is None or len(model_df) == 0:
            st.warning("⚠️ No model data available. Please complete the analysis in previous tabs.")
            st.stop()
            
        # Get the selected class from tab3 if available
        selected_class = st.session_state.get("model_class_selector", model_df.index[-1])
        
        # Create tabs for different summary views
        summary_tab1, summary_tab2 = st.tabs(["Modeling performance", "Report"])
        
        with summary_tab1:
            # Display options
            show_all = st.checkbox("Show full table", value=True)
            
            # Display the data
            if show_all:
                st.dataframe(model_df)
            else:
                # Show a smaller portion of the dataframe around the selected class
                try:
                    start_idx = max(0, model_df.index.get_loc(selected_class) - 2)
                    end_idx = min(len(model_df), model_df.index.get_loc(selected_class) + 3)
                    st.dataframe(model_df.iloc[start_idx:end_idx])
                except:
                    # Fallback if there's an issue with the index
                    st.dataframe(model_df.head())
                    
            # Download options
            csv = model_df.to_csv().encode('utf-8')
            st.download_button(
                label="Download data as CSV",
                data=csv,
                file_name='model_summary.csv',
                mime='text/csv',
            )
            
            # Additional summary information
            st.markdown("### Model Comparison")
            
            # Create a metrics comparison
            col1, col2, col3 = st.columns(3)
            
            # Find best models by different metrics
            try:
                best_r2 = model_df['R2'].idxmax()
                best_mse = model_df['MSE'].idxmin()
                best_rel_diff = model_df['Mean relat diff'].idxmin()
                
                with col1:
                    st.metric("Best R² Class", f"Class {best_r2}", f"{model_df.loc[best_r2, 'R2']*100:.2f}%")
                    
                with col2:
                    st.metric("Best MSE Class", f"Class {best_mse}", f"{model_df.loc[best_mse, 'MSE']:.4f}")
                    
                with col3:
                    st.metric("Best Rel. Diff Class", f"Class {best_rel_diff}", f"{model_df.loc[best_rel_diff, 'Mean relat diff']:.2f}%")
            except Exception as e:
                st.error(f"Error finding best models: {str(e)}")

            st.markdown("### Mean Relative Difference vs R² Scatter Plot")
                
            # Create the scatter plot
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Plot all points
            scatter = ax.scatter(model_df['R2'], model_df['Mean relat diff'], s=80, alpha=0.7, color='blue')
            
            # Find best classes
            best_r2_class = model_df['R2'].idxmax()
            best_mse_class = model_df['MSE'].idxmin()
            best_mrd_class = model_df['Mean relat diff'].idxmin()
            
            # Highlight the best R² class in green
            ax.scatter(model_df.loc[best_r2_class, 'R2'], model_df.loc[best_r2_class, 'Mean relat diff'], 
                    s=120, color='green', marker='*', label=f'Best R² Class {best_r2_class}')
            
            # Highlight the best MRD class in green
            ax.scatter(model_df.loc[best_mrd_class, 'R2'], model_df.loc[best_mrd_class, 'Mean relat diff'], 
                    s=120, color='green', marker='o', label=f'Best MRD Class {best_mrd_class}')
            
            # Highlight the selected class in orange
            ax.scatter(model_df.loc[selected_class, 'R2'], model_df.loc[selected_class, 'Mean relat diff'], 
                    s=120, color='orange', label=f'Selected Class {selected_class}')
            
            # Add labels to points
            for idx, row in model_df.iterrows():
                ax.annotate(f"{idx}", (row['R2'], row['Mean relat diff']), fontsize=9)
            
            ax.set_xlabel('R² (higher is better)')
            ax.set_ylabel('Mean Relative Difference % (lower is better)')
            ax.set_title('Model Performance: Mean Relative Difference vs R²')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            st.pyplot(fig)
        with summary_tab2:
                # Plot Mean Relative Difference vs R²
                st.markdown("### Modeling report")
                st.markdown("Feature not yet available")
                #st.write(st.session_state)
                        
#==========================================================================
# TAB 5: DOCUMENTATION AND HELP
#==========================================================================
      
    with tab5:
            st.subheader("Documentation and Help")
            
            # Initialize session state
            if "help_selected" not in st.session_state:
                st.session_state.help_selected = "Introduction"

            if "distribution_subpage" not in st.session_state:
                st.session_state.distribution_subpage = None
            
            col1, col2 = st.columns([1, 3])

            with col1:
                if st.button("Introduction", key="btn_intro"):
                    st.session_state.help_selected = "Introduction"
                    st.session_state.distribution_subpage = None

                if st.button("Statistical distributions", key="btn_stats"):
                    st.session_state.help_selected = "Statistical distributions"
                    st.session_state.distribution_subpage = None

                if st.button("User guide", key="btn_guide"):
                    st.session_state.help_selected = "User guide"
                    st.session_state.distribution_subpage = None

                if st.button("FAQ", key="btn_faq"):
                    st.session_state.help_selected = "FAQ"
                    st.session_state.distribution_subpage = None

            with col2:
                if st.session_state.help_selected == "Introduction":
                    st.markdown("### 📘 Introduction")
                    st.markdown(
                        "### This modelisation tool is to be used to:\n"
                        "- Obtain parameters of laws (LogNormal, Normal, and Beta) necessary for sizing organs/components/functions of our vehicles.\n"
                        "- The **median rank method** in the tool helps estimate *severe* clients who are not found in small-sized samples (~50 to 500 individuals)."
                    )

                    st.markdown(
                        "### 📏 Usage rules based on sample size:\n"
                        "**a. Sample with number of unique individuals < 30-50**  \n"
                        "→ No modelling: only communicate the characteristic values of the sample (1%, 50%, 99%)\n\n"
                        "**b. Sample with 30-50 < Number of unique individuals < 500**  \n"
                        "→ Modelling using the median rank method\n\n"
                        "**c. Sample with number of unique individuals > 500**  \n"
                        "→ Estimate the parameters of statistical distributions"
                    )

                    st.markdown(
                        "### ℹ️ Clarifications:\n"
                        "- All samples constructed from referenced journeys must be modeled using the median rank method (case b above).\n"
                        "- If a sample of 300 unique individuals (PREVEC or other) is artificially inflated to 700 virtual individuals: model the sample (case b above).\n"
                        "- If a sample of 700 unique individuals (PREVEC or other) is artificially inflated to 1500 virtual individuals: estimate distribution parameters (case c above)."
                    )

                    st.markdown(
                        "### ⚠️ Note:\n"
                        "*Each sample is unique.* Sometimes it's impossible to model using the median rank method. In such cases, it's better to evaluate whether estimation is more suitable or fallback on simply communicating characteristic values. This is not a hard science — you need to check case by case and choose the most appropriate approach for the study."
                    )

                elif st.session_state.help_selected == "Statistical distributions":
                    st.markdown("### 📊 Statistical Distributions")

                    st.markdown("#### Select a distribution to learn more:")

                    distributions = [
                        "Normal distribution", "Lognormal distribution", "Beta distribution", "Weibull distribution",
                        "Gamma distribution", "Exponential distribution", "Uniform distribution", "Triangular distribution",
                        "Logistic distribution", "Pareto distribution", "Student's t distribution", "Gumbel distribution"
                    ]

                    # Create 3 columns for the buttons in each row
                    cols = st.columns(3)

                    for i, dist_name in enumerate(distributions):
                        if cols[i % 3].button(dist_name, key=f"dist_btn_{i}"):
                            # Store a simpler key name for session state from the button label
                            key = dist_name.split()[0].replace("'", "").replace(".", "").replace("'", "")  # e.g. "Student's t distribution" -> "Students"
                            # Special cases:
                            if dist_name == "Student's t distribution":
                                key = "Student_t"
                            elif dist_name == "Normal distribution":
                                key = "Normal"
                            elif dist_name == "Lognormal distribution":
                                key = "Lognormal"
                            elif dist_name == "Beta distribution":
                                key = "Beta"
                            elif dist_name == "Weibull distribution":
                                key = "Weibull"
                            elif dist_name == "Gamma distribution":
                                key = "Gamma"
                            elif dist_name == "Exponential distribution":
                                key = "Exponential"
                            elif dist_name == "Uniform distribution":
                                key = "Uniform"
                            elif dist_name == "Triangular distribution":
                                key = "Triangular"
                            elif dist_name == "Logistic distribution":
                                key = "Logistic"
                            elif dist_name == "Pareto distribution":
                                key = "Pareto"
                            elif dist_name == "Gumbel distribution":
                                key = "Gumbel"
                            st.session_state.distribution_subpage = key

                    # Then display content based on st.session_state.distribution_subpage as before
                    dist = st.session_state.get("distribution_subpage", "")

                    if dist == "Normal":
                        st.markdown("#### 📈 Normal Distribution\nThe normal distribution is symmetric and bell-shaped, describing many natural phenomena.")
                        st.latex(r"f(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x - \mu)^2}{2\sigma^2}}")
                        st.latex(r"F(x) = \frac{1}{2} \left[ 1 + \text{erf}\left( \frac{x - \mu}{\sigma\sqrt{2}} \right) \right]")
                        st.markdown("Used for modeling natural phenomena like heights, measurement errors, and test scores.")

                    elif dist == "Lognormal":
                        st.markdown("#### 📉 Lognormal Distribution\nThe lognormal distribution is right-skewed and models multiplicative processes.")
                        st.latex(r"f(x) = \frac{1}{x\sigma\sqrt{2\pi}} e^{-\frac{(\ln(x) - \mu)^2}{2\sigma^2}}")
                        st.latex(r"F(x) = \frac{1}{2} \left[ 1 + \text{erf}\left( \frac{\ln(x) - \mu}{\sigma\sqrt{2}} \right) \right]")
                        st.markdown("Useful in finance (stock prices) and environmental modeling.")

                    elif dist == "Beta":
                        st.markdown("#### 🎲 Beta Distribution\nModels data bounded between 0 and 1, often used for probabilities.")
                        st.latex(r"f(x) = \frac{x^{\alpha-1}(1 - x)^{\beta-1}}{B(\alpha, \beta)}")
                        st.latex(r"F(x) = I_x(\alpha, \beta)")
                        st.markdown("Common in Bayesian inference and modeling random proportions.")

                    elif dist == "Weibull":
                        st.markdown("#### 🏃 Weibull Distribution\nCommon in reliability engineering and failure time analysis.")
                        st.latex(r"f(x) = \lambda k x^{k-1} e^{-(x/\lambda)^k}")
                        st.latex(r"F(x) = 1 - e^{-(x/\lambda)^k}")
                        st.markdown("Often used to model failure rates and survival data.")

                    elif dist == "Gamma":
                        st.markdown("#### 🌀 Gamma Distribution\nUsed to model waiting times and positively skewed data.")
                        st.latex(r"f(x) = \frac{x^{k-1} e^{-x/\theta}}{\Gamma(k)\theta^k}")
                        st.latex(r"F(x) = \frac{\gamma(k, x/\theta)}{\Gamma(k)}")
                        st.markdown("Applications in queuing theory, insurance risk, and reliability.")

                    elif dist == "Exponential":
                        st.markdown("#### ⏳ Exponential Distribution\nModels time between events in a Poisson process.")
                        st.latex(r"f(x) = \lambda e^{-\lambda x}")
                        st.latex(r"F(x) = 1 - e^{-\lambda x}")
                        st.markdown("Used in reliability engineering, physics, and service models.")

                    elif dist == "Uniform":
                        st.markdown("#### ➖ Uniform Distribution\nAll outcomes in a range are equally likely.")
                        st.latex(r"f(x) = \frac{1}{b - a}")
                        st.latex(r"F(x) = \frac{x - a}{b - a}")

    with tab6:
            st.subheader("About")
            # Timeline data embedded directly
            timeline_json_data = {
                "title": {
                    "text": {
                        "headline": "Version History",
                        "text": "Updates of the statistical tool"
                    }
                },
                "events": [
                    {
                        "start_date": {"year": 2025, "month": 6, "day": 11},
                        "text": {
                            "headline": "V5.0",
                            "text": "Changed the tool's format from Excel to Python <br> Streamlit GUI <br> Added more statistical distribution functions <br> Automated the distribution function selection based on input sample data <br>Automated the selection of the best Class modeled by the best model based on best data fit.<br> Detailed computation summary<br><br><b>Editor:</b> <b>Ghazzar Ayoub & Helmi KLAI</b><br><br><span style='color: green; font-weight: bold;'>✅ This is the current version you are using.</span>"
                        },
                        "background": {
                            "color": "#96c283"
                        }
                    },                
                    {
                        "start_date": {"year": 2022, "month": 10, "day": 14},
                        "text": {
                            "headline": "V4.1",
                            "text": "Added a new tab explaining the purpose of the tool + English illustration callouts.<br><br><b>Editor:</b> <b>Grégory BOUQUIN</b>"
                        }
                        
                    },
                    {
                        "start_date": {"year": 2019, "month": 9, "day": 18},
                        "text": {
                            "headline": "V4.0",
                            "text": "Integration of 6 tabs: 'Statistical Toolbox'.<br><br><b>Editor:</b> <b>Fabrice BOURET</b>"
                        }
                    },
                    {
                        "start_date": {"year": 2018, "month": 4, "day": 17},
                        "text": {
                            "headline": "V3.16",
                            "text": "User guide for BETA distribution usage.<br><br><b>Editors:</b> <b>Hind REZZOUQI</b>, <b>Grégory BOUQUIN</b>"
                        }
                    },
                    {
                        "start_date": {"year": 2017, "month": 12, "day": 18},
                        "text": {
                            "headline": "V3.15",
                            "text": "Display improvements.<br><br><b>Editor:</b> <b>Grégory BOUQUIN</b>"
                        }
                    },
                    {
                        "start_date": {"year": 2014, "month": 10, "day": 3},
                        "text": {
                            "headline": "V3.14",
                            "text": "Fix for population coverage display issue (bars not appearing in some cases).<br><br><b>Editor:</b> <b>Grégory BOUQUIN</b>"
                        }
                    },
                    {
                        "start_date": {"year": 2013, "month": 1, "day": 21},
                        "text": {
                            "headline": "V0.0",
                            "text": "Initial tool setup.<br><br><b>Editor:</b> <b>Grégory BOUQUIN</b>"
                        }
                    }
                    # 🔁 You can continue adding the rest here similarly
                ]
            }
            
            timeline_json_data["events"].sort(key=lambda x: (x["start_date"]["year"], 
                                                    x["start_date"].get("month", 1), 
                                                    x["start_date"].get("day", 1)),
                                    reverse=True)
            timeline(timeline_json_data, height=600)                  

data0 = [
    40000, 40000, 80000, 120000, 120000, 160000, 160000, 200000, 240000, 280000,
    320000, 480000, 600000, 640000, 680000, 720000, 840000,
    960000, 1000000, 1000000, 1160000, 1240000, 1400000, 1520000, 1560000, 1600000, 1640000, 1680000, 1680000, 1760000,
    1760000, 2080000, 2240000, 2320000, 2400000, 2480000, 2600000, 2760000,
    2840000, 2880000, 3040000, 3120000, 3200000, 3240000, 3280000,
    3360000, 3360000, 3400000, 3640000, 3680000, 3800000,
    3800000, 3880000, 4000000, 4080000, 4120000, 4360000, 4360000, 4600000,
    4800000, 5040000, 5280000, 5480000, 5640000, 5920000, 6160000, 6200000,
    7280000, 7320000, 8160000, 8400000, 8600000, 8640000, 8920000, 8960000,
    9360000, 9400000, 9440000, 9480000, 9520000, 9600000, 9880000, 10360000,
    10600000, 10640000, 11280000, 11880000, 11920000, 12120000, 12200000,
    14000000, 14160000, 14880000, 15000000, 15000000, 15760000, 16440000,
    17200000, 17440000, 17880000, 18760000, 20400000, 40840000
]

def select_excel_file(title="Select Excel File", initial_dir=None):
    """
    Opens a file dialog to select an Excel file using PyQt5
    
    Parameters:
    title (str): Dialog window title
    initial_dir (str): Initial directory to open in the dialog
    
    Returns:
    str: Path to the selected file, or None if canceled
    """
    try:
        from PyQt5.QtWidgets import QApplication, QFileDialog
        import sys
        
        # Create a Qt application
        app = QApplication(sys.argv)
        
        # Set initial directory (default to current directory)
        if initial_dir is None:
            initial_dir = os.getcwd()
        
        # Open file dialog
        file_path, _ = QFileDialog.getOpenFileName(
            None,
            title,
            initial_dir,
            "Excel Files (*.xlsx);;All Files (*)"
        )
        
        # Clean up the application
        app.quit()
        
        # Return the selected file path (will be empty string if canceled)
        return file_path if file_path else None
    
    except ImportError:
        print("PyQt5 is not installed. Using alternative method.")
        return select_excel_file_alternative(title, initial_dir)

def select_excel_file_alternative(title="Select Excel File", initial_dir=None):
    """
    Alternative file selection using Windows API directly via subprocess
    
    Parameters:
    title (str): Dialog window title (not used in this implementation)
    initial_dir (str): Initial directory (not used in this implementation)
    
    Returns:
    str: Path to the selected file, or None if canceled
    """
    try:
        import subprocess
        import os
        
        # PowerShell command to open file dialog
        ps_cmd = '''
        [System.Reflection.Assembly]::LoadWithPartialName("System.windows.forms") | Out-Null
        $OpenFileDialog = New-Object System.Windows.Forms.OpenFileDialog
        $OpenFileDialog.InitialDirectory = "{}"
        $OpenFileDialog.Filter = "Excel Files (*.xlsx)|*.xlsx|All Files (*.*)|*.*"
        $OpenFileDialog.FilterIndex = 1
        $OpenFileDialog.Title = "{}"
        $OpenFileDialog.Multiselect = $false
        $OpenFileDialog.ShowDialog() | Out-Null
        $OpenFileDialog.FileName
        '''.format(initial_dir or os.getcwd(), title)
        
        # Run PowerShell command and get output
        result = subprocess.check_output(["powershell", "-Command", ps_cmd], text=True).strip()
        
        # Return the file path or None if empty
        return result if result else None
    
    except Exception as e:
        print(f"Error using file dialog: {e}")
        return None



#streamlit run "C:\Users\SF96268\Desktop\docs\automate modelisation\Nouveau dossier\Modeling_tool_V5.0\modelisation_DAFE_V5.2.py"

if __name__ == "__main__":
    # Protect the entry point for Windows
    import multiprocessing
    multiprocessing.freeze_support()

    nb_c = 16 #max number of classes
    mrd_threshold = 10.0 #maximum acceptable limit for mean relative differences for p1% p50% and p99%
    d=0 #horizontal median offset for all distributions 0 is by default, it is not recommended to change it 

    i_class_n=nb_c
    streamlit_web_page(None, None, nb_c,mrd_threshold)

    