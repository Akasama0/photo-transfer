# SNN Digit Lab

Run the app on your Windows computer to classify handwritten digits 0–9. The integer all-LIF model uses 784 input neurons, ten output neurons, and 32 ticks.

1. Extract the ZIP and open a terminal in the extracted folder.
2. Run `python -m pip install -r requirements.txt` using the Python that runs the server. If the Windows launcher uses Anaconda, run this command in Anaconda Prompt.
3. Start the server with `python server.py --host 0.0.0.0` or double-click `Start_Digit_Lab.cmd`.
4. Connect the computer and phone to the same trusted Wi-Fi. Scan the QR code in the startup window with your phone camera, or open the printed phone URL manually, including the part after #. The 127.0.0.1 URL is for the computer itself. If Windows asks, allow Python on private networks only. If the detected address belongs to a VPN or virtual adapter, use the Wi-Fi IPv4 address shown by `ipconfig`.
5. Optionally choose an expected digit. Tap **Take a photo**, then accept the photo in the camera. Review the square crop and tap **Use square photo** to upload it. **Choose a photo** uploads existing JPEG, PNG, or WebP files directly.

Each capture saves the uploaded photo, the centered input before sharpening, the 28×28 pixels used for classification, the result JSON, and a verification vector with 784 pixels, ten spike counts, and the predicted digit.

Use a single handwritten digit on plain paper and crop close enough to exclude other objects. The highest spike count wins, with ties going to the lowest tied digit. Keep the terminal open while using the app. The phone URL changes when the server restarts. The server uses HTTP on your local network, so use trusted Wi-Fi and do not share the pairing URL or forward the port.

The server loads the included 28×28 Python model, which scored 345 out of 360 on held-out scikit-learn digits resized to 28×28. Use `--model` to run the server with another compatible model.

## 28 x 28 sharpening

Choose Off, Mild, or Strong before submitting a photo. The page defaults to Mild. The classifier and verification vector use the displayed 28 x 28 input. Each capture also saves the unsharpened grid as input_28x28_raw.png. Use Off for the original preprocessing.
