import cv2
import numpy as np

real_path = "data/hospital1/1.png"
generated_path = "outputs/epoch_results/epoch_100_68.png"

real = cv2.imread(real_path, cv2.IMREAD_GRAYSCALE)
gen = cv2.imread(generated_path, cv2.IMREAD_GRAYSCALE)

gen = cv2.resize(gen, (real.shape[1], real.shape[0]))

real = real.astype("float32") / 255.0
gen = gen.astype("float32") / 255.0

mse = np.mean((real - gen) ** 2)

if mse == 0:
    psnr = 100
else:
    psnr = 20 * np.log10(1.0 / np.sqrt(mse))

print("\n================ Evaluation Results ================")
print("{:<20} {:<15}".format("Metric", "Value"))
print("----------------------------------------------------")
print("{:<20} {:<15}".format("MSE", round(mse,6)))
print("{:<20} {:<15}".format("PSNR (dB)", round(psnr,2)))
print("====================================================")


