import numpy as np

def normalize_col_vec(X):
    for col in range(X.shape[1]):
        X[:, col] /= np.linalg.norm(X[:,col])
    return X


def draw_trace_3d(fig, trace_3d, color, label, marker_size=4):
    # fig is the go.Figure() object to put the trace into
    # trace_3d is a t x 3 trace, where t is the number of datapoints, i.e. timepoint
    # rbga is a list of values between 0-255 for the 1st 3 elements representing rgb color, and the last is the value of alpha between 0-1
    if isinstance(color, list) or isinstance(color, np.ndarray):
        color = f'rgba({color[0]}, {color[1]}, {color[2]}, {color[3]})'
    while trace_3d.shape[1] < 3: # make sure trace is 3d, if not then fill up to 3 dimensions with 0s
        trace_3d = np.concatenate([trace_3d, np.zeros((trace_3d.shape[0], 1))], axis=1)
    # plot full trace
    fig.add_trace(go.Scatter3d(x=trace_3d[:, 0], y=trace_3d[:, 1], z=trace_3d[:, 2], line_color=color, marker_size=marker_size, marker_color=color, mode='markers', marker_symbol='circle', line_width=0.1, name=label, showlegend=True))
    # plot beginning marker
    fig.add_trace(go.Scatter3d(x=[trace_3d[0, 0]], y=[trace_3d[0, 1]], z=[trace_3d[0, 2]], line_color=color, marker_size=marker_size+2, marker_color=color, mode='markers', marker_symbol='circle', line_width=0.1))
    # plot end marker
    fig.add_trace(go.Scatter3d(x=[trace_3d[-1, 0]], y=[trace_3d[-1, 1]], z=[trace_3d[-1, 2]], line_color=color, marker_size=marker_size+2, marker_color=color, mode='markers', marker_symbol='diamond', line_width=0.1))
    return fig