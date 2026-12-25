"""Draw a whole flow from three sensors: ten lines of NumPy, for FlowMLLab film 08.
Put this file next to wake_pictures.npz and run it. It learns six patterns from the first 116 pictures of the wake (three beats)
and draws the next 116 pictures from the readings of three sensors. The sensors have no noise here."""
import numpy as np
z = np.load('wake_pictures.npz')
wake, feel, n = z['usual'].astype(float), z['usual_readings'].astype(float), int(z['pictures_to_learn_from'])
A = wake.reshape(len(wake), -1); mean = A[:n].mean(0); level = feel[:n].mean(0)    # one line per picture
P = np.linalg.svd(A[:n] - mean, full_matrices=False)[2][:6]                          # the six patterns
amounts = (A[:n] - mean) @ P.T                                                       # how much of each pattern is in each picture
at_sensors = np.linalg.lstsq(amounts, feel[:n] - level, rcond=None)[0]               # what the sensors feel of each pattern
found = np.linalg.solve(at_sensors.T, (feel[n:] - level).T).T                        # six readings, six unknown numbers
drawn = mean + found @ P; new = A[n:]
print(f'{100 * np.sqrt(((drawn - new)**2).sum() / ((new - mean)**2).sum()):.1f}% off')

# Things to try:
# - four or eight patterns with the same three sensors (use np.linalg.lstsq in place of np.linalg.solve)
# - noise in the readings: feel + 0.02 * 0.2 * np.random.randn(*feel.shape)
# - the visitor: z['visitor'] and z['visitor_readings'], with the patterns of the usual wake
# - the witness: compare z['visitor_witness'] with the drawing at the place z['witness'] (coordinates in z['x'] and z['y'])
