import numpy as np


def r_squared_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    """
    Calculates the R-squared score
    
    Parameters
    ----------
    y_true : numpy.ndarray
        The actual target values.
    y_pred : numpy.ndarray
        The predicted target values.
        
    Returns
    -------
    float
        The R-squared score. A score of 1.0 indicates perfect predictions.
    """
    # Calculate the mean of the true values
    y_mean = np.mean(y_true)
    
    # Sum of Squares of Residuals (Errors)
    ss_res = np.sum((y_true - y_pred) ** 2)
    
    # Total Sum of Squares (Variance of the data)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    
    # Handle the edge case where the variance of the data is 0
    if ss_tot == 0:
        return 0.0
        
    return 1 - (ss_res / ss_tot)