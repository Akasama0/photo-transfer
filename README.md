# SNN Digit Lab

Run the app on your Windows computer to classify handwritten digits 0–9. The integer all-LIF model uses 64 input neurons, ten output neurons, and 32 ticks.

1. Extract the ZIP and open a terminal in the extracted folder.
2. Run `python -m pip install -r requirements.txt` using the Python that runs the server. If the Windows launcher uses Anaconda, run this command in Anaconda Prompt.
3. Start the server with `python server.py --host 0.0.0.0` or double-click `Start_Digit_Lab.cmd`.
4. Connect the computer and phone to the same trusted Wi-Fi. Scan the QR code in the startup window with your phone camera, or open the printed phone URL manually, including the part after #. The 127.0.0.1 URL is for the computer itself. If Windows asks, allow Python on private networks only. If the detected address belongs to a VPN or virtual adapter, use the Wi-Fi IPv4 address shown by `ipconfig`.
5. Optionally choose an expected digit. Tap **Take a photo**, then accept the photo in the camera. Review the square crop and tap **Use square photo** to upload it. **Choose a photo** uploads existing JPEG, PNG, or WebP files directly.

Each capture is saved in its own folder under `captures` with the uploaded photo, a centered 28×28 image, the actual 8×8 grayscale input, the results JSON, and a verification vector. Each vector contains 64 pixel values, ten spike counts in digit order, and the predicted digit. The original Nano 9K testbench expects the legacy two-output vector format. For legacy vectors from photos, run `python test_new_images.py --model digit_weights.vh PHOTO.jpg`.

Use a single handwritten digit on plain paper and crop close enough to exclude other objects. The highest spike count wins, with ties going to the lowest tied digit. Keep the terminal open while using the app. The phone URL changes when the server restarts. The server uses HTTP on your local network, so use trusted Wi-Fi and do not share the pairing URL or forward the port.

Run `python train.py` to regenerate the included ten-class model using the bundled scikit-learn digits dataset. To train on MNIST instead, run `python train.py PATH_TO_MNIST` with the four original gzip files in that directory. The included model scored 435 out of 450 on its held-out scikit-learn split. Phone-photo accuracy can differ.

## 8 x 8 sharpening

Choose Off, Mild, or Strong before submitting a photo. The page defaults to Mild. The classifier and RTL vector use the displayed 8 x 8 input. Each capture also saves the unsharpened grid as input_8x8_raw.png. Use Off for the original preprocessing.
