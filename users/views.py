import os
from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib import messages
import numpy as np
import joblib

# Keep the rest of the existing functions from the original file
def Prediction(request):
    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')

    if request.method == "POST":

        model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'ddos_model.pkl')
        scaler_path = os.path.join(settings.BASE_DIR, 'ml_models', 'scaler.pkl')
        columns_path = os.path.join(settings.BASE_DIR, 'ml_models', 'columns.pkl')
        if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(columns_path):
            return render(request, 'users/detection.html', {'result': 'Model or scaler not trained yet. Please run training first.'})

        try:
            # Load columns to ensure correct feature order
            columns = joblib.load(columns_path)

            # Create input data dictionary
            input_data_dict = {}
            missing_fields = []
            invalid_fields = []

            for col in columns:
                # Map form field names to dataset column names
                form_field_map = {
                    'tcp.srcport': 'tcp_srcport',
                    'tcp.dstport': 'tcp_dstport',
                    'ip.proto': 'ip_proto',
                    'frame.len': 'frame_len',
                    'tcp.flags.syn': 'tcp_flags_syn',
                    'tcp.flags.reset': 'tcp_flags_reset',
                    'tcp.flags.push': 'tcp_flags_push',
                    'tcp.flags.ack': 'tcp_flags_ack',
                    'ip.flags.mf': 'ip_flags_mf',
                    'ip.flags.df': 'ip_flags_df',
                    'ip.flags.rb': 'ip_flags_rb',
                    'tcp.seq': 'tcp_seq',
                    'tcp.ack': 'tcp_ack',
                    'Packets': 'packets',
                    'Bytes': 'bytes',
                    'Tx Packets': 'tx_packets',
                    'Tx Bytes': 'tx_bytes',
                    'Rx Packets': 'rx_packets',
                    'Rx Bytes': 'rx_bytes'
                }

                form_field = form_field_map.get(col, col)
                value = request.POST.get(form_field)

                # Check for missing fields
                if value is None or value == '':
                    missing_fields.append(form_field)
                    input_data_dict[col] = 0.0  # Default to 0
                else:
                    try:
                        input_data_dict[col] = float(value)
                    except (ValueError, TypeError):
                        invalid_fields.append(f"{form_field}: '{value}'")
                        input_data_dict[col] = 0.0  # Default to 0

            # Report issues if any
            if missing_fields:
                print(f"Missing fields: {missing_fields}")
                return render(request, 'users/detection.html', {'result': f'Missing required fields: {", ".join(missing_fields)}. Please fill all fields.'})
            if invalid_fields:
                print(f"Invalid fields: {invalid_fields}")
                return render(request, 'users/detection.html', {'result': f'Invalid input values: {", ".join(invalid_fields)}. Please enter valid numbers.'})

            # Create input data array in correct order
            input_data = np.array([[input_data_dict[col] for col in columns]])

        except Exception as e:
            return render(request, 'users/detection.html', {'result': f'Error processing input: {str(e)}. Please try again.'})

        # Load scaler and scale input
        scaler = joblib.load(scaler_path)
        input_data_scaled = scaler.transform(input_data)

        # Load trained model
        model = joblib.load(model_path)

        try:
            # Predict
            prediction = model.predict(input_data_scaled)
            # Convert prediction to human-readable result
            # 0 = Benign, 1 = DDoS (based on label encoding)
            result = "Benign" if prediction[0] == 0 else "DDoS"
        except Exception as e:
            result = f'Prediction error: {str(e)}'

        # Display the result in detection.html
        return render(request, 'users/detection.html', {'result': result})

    return render(request, 'users/test_input.html')

# Rest of the functions remain the same as original

def ViewDataset(request):
    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')

    original_path = os.path.join(settings.MEDIA_ROOT, 'APA-DDoS-Dataset_balanced_dataset.csv')

    if not os.path.exists(original_path):
        return render(request, 'users/viewData.html', {'data': '<p>Dataset not found.</p>'})

    try:
        import pandas as pd

        # Read all rows from the dataset
        df_full = pd.read_csv(original_path)
        label_counts = df_full['Label'].value_counts().to_dict()

        # Display more samples per label
        sample_per_label = 200
        df_sample = df_full.groupby('Label', sort=False).apply(
            lambda grp: grp.sample(n=min(sample_per_label, len(grp)), random_state=42)
        ).reset_index(drop=True)

        # Display ALL columns from the dataset
        # No column filtering - show everything

        df_sample_html = df_sample.to_html(index=None, classes='table table-striped')
        return render(request, 'users/viewData.html', {
            'data': df_sample_html,
            'label_counts': label_counts,
        })
    except Exception as e:
        return render(request, 'users/viewData.html', {'data': f'<p>Error loading dataset: {str(e)}</p>'})

from django.shortcuts import render, redirect
from .models import UserRegistrationModel
from django.contrib import messages

def UserRegisterActions(request):
    if request.method == 'POST':
        user = UserRegistrationModel(
            name=request.POST['name'],
            loginid=request.POST['loginid'],
            password=request.POST['password'],
            mobile=request.POST['mobile'],
            email=request.POST['email'],
            locality=request.POST['locality'],
            address=request.POST['address'],
            city=request.POST['city'],
            state=request.POST['state'],
            status='waiting'
        )
        user.save()
        messages.success(request,"Registration successful!")
    return render(request, 'UserRegistrations.html')

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                data = {'loginid': loginid}
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})

def UserHome(request):
    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')
    return render(request, 'users/UserHomePage.html', {})

def index(request):
    return render(request,"index.html")

import random
from django.shortcuts import render, redirect
from django.core.mail import send_mail
from django.contrib import messages
from .models import UserRegistrationModel

otp_storage = {}  # Temporary dictionary to store OTPs

def send_otp(email):
    otp = random.randint(100000, 999999)  # Generate a 6-digit OTP
    otp_storage[email] = otp

    subject = "Password Reset OTP"
    message = f"Your OTP for password reset is: {otp}"
    from_email = "saikumardatapoint1@gmail.com"  # Change this to your email
    send_mail(subject, message, from_email, [email])

    return otp

def forgot_password(request):
    if request.method == "POST":
        email = request.POST.get("email")

        if UserRegistrationModel.objects.filter(email=email).exists():
            send_otp(email)
            request.session["reset_email"] = email  # Store email in session
            return redirect("verify_otp")
        else:
            messages.error(request, "Email not registered!")

    return render(request, "users/forgot_password.html")

def verify_otp(request):
    if request.method == "POST":
        otp_entered = request.POST.get("otp")
        email = request.session.get("reset_email")

        if otp_storage.get(email) and str(otp_storage[email]) == otp_entered:
            return redirect("reset_password")
        else:
            messages.error(request, "Invalid OTP!")

    return render(request, "users/verify_otp.html")

def reset_password(request):
    if request.method == "POST":
        new_password = request.POST.get("new_password")
        email = request.session.get("reset_email")

        if UserRegistrationModel.objects.filter(email=email).exists():
            user = UserRegistrationModel.objects.get(email=email)
            user.password = new_password  # Updating password
            user.save()
            messages.success(request, "Password reset successful! Please log in.")
            return redirect("UserLoginCheck")

    return render(request, "users/reset_password.html")

def predict_ddos(request):
    if request.method == "POST":
        try:
            # Check if model and scaler files exist
            import os
            from django.conf import settings
            model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'ddos_model.pkl')
            scaler_path = os.path.join(settings.BASE_DIR, 'ml_models', 'scaler.pkl')
            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                return render(request, "users/detection.html", {"result": "Model or scaler not trained yet. Please run training first."})

            # Load model and scaler
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)

            # Get input values from form
            feature_values = [
                int(request.POST.get('tcp_srcport')),
                int(request.POST.get('tcp_dstport')),
                int(request.POST.get('ip_proto')),
                int(request.POST.get('frame_len')),
                int(request.POST.get('tcp_flags_syn')),
                int(request.POST.get('tcp_flags_reset')),
                int(request.POST.get('tcp_flags_push')),
                int(request.POST.get('tcp_flags_ack')),
                int(request.POST.get('ip_flags_mf')),
                int(request.POST.get('ip_flags_df')),
                int(request.POST.get('ip_flags_rb')),
                int(request.POST.get('packets')),
                int(request.POST.get('bytes')),
                int(request.POST.get('tx_packets')),
                int(request.POST.get('tx_bytes')),
                int(request.POST.get('rx_packets')),
                int(request.POST.get('rx_bytes'))
            ]

            # Convert to numpy array
            data = np.array([feature_values])

            # Scale data
            data_scaled = scaler.transform(data)

            # Prediction
            prediction = model.predict(data_scaled)[0]

            result = "DDoS" if prediction == 1 else "Benign"

            return render(request, "users/detection.html", {"result": result})

        except Exception as e:
            return render(request, "users/detection.html", {"result": str(e)})

    return render(request, "users/test_input.html")

def predict_ddos_dynamic(request):
    if request.method == "POST":
        try:
            # Load saved files
            import os
            from django.conf import settings
            model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'ddos_model.pkl')
            scaler_path = os.path.join(settings.BASE_DIR, 'ml_models', 'scaler.pkl')
            columns_path = os.path.join(settings.BASE_DIR, 'ml_models', 'columns.pkl')

            if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(columns_path):
                return render(request, "users/detection.html", {"result": "Model or scaler not trained yet. Please run training first."})

            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            columns = joblib.load(columns_path)

            data = []

            # Get all features dynamically
            for col in columns:
                value = request.POST.get(col)

                # If empty → 0
                if value is None or value == "":
                    value = 0

                data.append(float(value))

            # Convert to numpy array
            data = np.array([data])

            # Scale
            data_scaled = scaler.transform(data)

            # Predict
            prediction = model.predict(data_scaled)[0]

            result = "DDoS" if prediction == 1 else "Benign"

            return render(request, "users/detection.html", {"result": result})

        except Exception as e:
            return render(request, "users/detection.html", {"result": str(e)})

    return render(request, "users/test_input.html")
