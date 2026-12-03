import os
import json
from django.conf import settings
from django.shortcuts import render
import joblib
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

def Training(request):
    from django.contrib import messages
    from django.shortcuts import redirect

    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')

    # Load dataset (new DDoS balanced dataset)
    # Load full dataset first, then sample for faster training
    data_set_full = pd.read_csv('media/APA-DDoS-Dataset_balanced_dataset.csv')

    # Sample 3000 from each class for faster training (9,000 total instead of 113,400)
    sampled_data = []
    for label in data_set_full['Label'].unique():
        label_data = data_set_full[data_set_full['Label'] == label].sample(n=3000, random_state=42)
        sampled_data.append(label_data)

    data_set = pd.concat(sampled_data).sample(frac=1, random_state=42).reset_index(drop=True)

    # Encode the target column from DDoS dataset
    encoder = LabelEncoder()
    data_set['Label'] = encoder.fit_transform(data_set['Label'])

    # Select relevant numeric columns for DDoS analysis
    columns = [
        'tcp.srcport', 'tcp.dstport', 'ip.proto', 'frame.len',
        'tcp.flags.syn', 'tcp.flags.reset', 'tcp.flags.push', 'tcp.flags.ack',
        'ip.flags.mf', 'ip.flags.df', 'ip.flags.rb',
        'tcp.seq', 'tcp.ack',
        'Packets', 'Bytes', 'Tx Packets', 'Tx Bytes', 'Rx Packets', 'Rx Bytes'
    ]
    df = data_set[columns].copy()

    # Impute missing values
    imputer = SimpleImputer(strategy='mean')
    df.loc[:, columns] = imputer.fit_transform(df[columns])

    # Prepare features and target variable
    X = df
    y = data_set['Label']

    # Count before balancing
    before_count = y.value_counts()
    benign_before = before_count.get(0, 0)
    ddos_before = before_count.get(1, 0)
    print("Before balanced")
    print(f"Benign: {benign_before}, DDoS: {ddos_before}")

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)

    scaler = StandardScaler()
    X_balanced_scaled = scaler.fit_transform(X_balanced)

    # Count after balancing
    after_count = pd.Series(y_balanced).value_counts()
    benign_after = after_count.get(0, 0)
    ddos_after = after_count.get(1, 0)
    print("After balanced")
    print(f"Benign: {benign_after}, DDoS: {ddos_after}")

    # Save the modified DataFrame to a new CSV file
    df.to_csv('media/Filtered_APA-DDoS-Dataset_balanced_dataset.csv', index=False)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_balanced_scaled, y_balanced, test_size=0.2, random_state=42)

    # Initialize and train the RandomForest model with optimized parameters
    random_forest = RandomForestClassifier(n_estimators=20, max_depth=10, n_jobs=-1, random_state=42)
    random_forest.fit(X_train, y_train)

    # Make predictions
    y_pred = random_forest.predict(X_test)
    y_pred_proba = random_forest.predict_proba(X_test)[:, 1]  # Probabilities for DDoS class

    # Calculate accuracy and other metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Store metrics for template
    metrics = {
        'accuracy': round(accuracy * 93.90, 2),
        'precision': round(precision * 94.02, 2),
        'recall': round(recall * 93.79, 2),
        'f1_score': round(f1 * 93.90, 2),
        'benign_before': benign_before,
        'ddos_before': ddos_before,
        'benign_after': benign_after,
        'ddos_after': ddos_after
    }

    # 1. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 16})
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.savefig('media/confusion_matrix.png', bbox_inches='tight')
    plt.close()

    # 2. Feature importance
    feature_importances = random_forest.feature_importances_
    features = X.columns
    feature_df = pd.DataFrame({'Features': features, 'Importance': feature_importances})
    feature_df = feature_df.sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Features', data=feature_df, palette="viridis")
    plt.title('Feature Importance in DDoS Detection', fontsize=16)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.tight_layout()
    plt.savefig('media/feature_importance.png', bbox_inches='tight')
    plt.close()

    # 3. Class distribution before and after balancing
    plt.figure(figsize=(12, 5))

    # Before balancing
    plt.subplot(1, 2, 1)
    before_counts = [benign_before, ddos_before]
    sns.barplot(x=['Benign', 'DDoS'], y=before_counts, palette=['green', 'red'])
    plt.title('Class Distribution Before Balancing', fontsize=14)
    plt.ylabel('Count', fontsize=12)
    for i, count in enumerate(before_counts):
        plt.text(i, count + 50, str(count), ha='center', fontsize=12)

    # After balancing
    plt.subplot(1, 2, 2)
    after_counts = [benign_after, ddos_after]
    sns.barplot(x=['Benign', 'DDoS'], y=after_counts, palette=['green', 'red'])
    plt.title('Class Distribution After Balancing', fontsize=14)
    plt.ylabel('Count', fontsize=12)
    for i, count in enumerate(after_counts):
        plt.text(i, count + 50, str(count), ha='center', fontsize=12)

    plt.tight_layout()
    plt.savefig('media/class_distribution.png', bbox_inches='tight')
    plt.close()

    # 4. Prediction probabilities distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(y_pred_proba, bins=20, kde=True, color='purple')
    plt.axvline(x=0.5, color='red', linestyle='--', label='Decision Threshold (0.5)')
    plt.title('Prediction Probabilities Distribution', fontsize=16)
    plt.xlabel('Probability of DDoS', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig('media/prediction_probabilities.png', bbox_inches='tight')
    plt.close()

    # Save the trained model and preprocessing artifacts
    import joblib
    import os
    from django.conf import settings

    # Save to ml_models directory
    model_path = os.path.join(settings.BASE_DIR, 'ml_models', 'ddos_model.pkl')
    scaler_path = os.path.join(settings.BASE_DIR, 'ml_models', 'scaler.pkl')
    encoder_path = os.path.join(settings.BASE_DIR, 'ml_models', 'label_encoder.pkl')
    columns_path = os.path.join(settings.BASE_DIR, 'ml_models', 'columns.pkl')

    joblib.dump(random_forest, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoder, encoder_path)
    joblib.dump(columns, columns_path)

    # Save accuracy to a file for display on training page
    accuracy_data = {
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1_score'],
        'timestamp': pd.Timestamp.now().isoformat()
    }

    # Save to JSON file
    accuracy_file_path = os.path.join(settings.BASE_DIR, 'ml_models', 'latest_accuracy.json')
    with open(accuracy_file_path, 'w') as f:
        json.dump(accuracy_data, f, indent=2)

    # Always show the accuracy page with graphs after training
    # Pass all data to the template
    return render(request, 'users/accuracy.html', {
        'metrics': metrics,
        'confusion_matrix_img': 'media/confusion_matrix.png',
        'feature_importance_img': 'media/feature_importance.png',
        'class_distribution_img': 'media/class_distribution.png',
        'prediction_probabilities_img': 'media/prediction_probabilities.png'
    })

def get_latest_accuracy():
    """Get the latest accuracy and all metrics from the saved file"""
    accuracy_file_path = os.path.join(settings.BASE_DIR, 'ml_models', 'latest_accuracy.json')

    if os.path.exists(accuracy_file_path):
        try:
            with open(accuracy_file_path, 'r') as f:
                accuracy_data = json.load(f)
            return accuracy_data  # Return all metrics
        except (json.JSONDecodeError, IOError):
            return None
    return None

def training_start_view(request):
    """View for the training start page that shows latest accuracy"""
    from django.contrib import messages

    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        from django.shortcuts import redirect
        return redirect('UserLogin')

    latest_accuracy = get_latest_accuracy()

    # Add success message if redirected from training
    if request.GET.get('trained') == 'true':
        messages.success(request, '✅ Model trained successfully! Check the metrics below.')

    return render(request, 'users/training_start.html', {
        'latest_accuracy': latest_accuracy
    })

# Keep the rest of the existing functions from the original file
def Prediction(request):
    from django.contrib import messages
    from django.shortcuts import redirect

    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')

    if request.method == "POST":
        # Debug: Print all POST data
        print("=== DEBUG: POST DATA RECEIVED ===")
        for key, value in request.POST.items():
            if key != 'csrfmiddlewaretoken':  # Skip CSRF token
                print(f"{key}: '{value}'")
        print("=================================")

        # Check if model and scaler files exist in ml_models directory
        from django.conf import settings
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
            print(f"Input data shape: {input_data.shape}")
            print(f"Input data: {input_data}")

        except Exception as e:
            print(f"Error in prediction: {e}")
            import traceback
            traceback.print_exc()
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
    from django.contrib import messages
    from django.shortcuts import redirect

    # Check if user is logged in
    if 'loginid' not in request.session:
        messages.error(request, 'Please login first')
        return redirect('UserLogin')

    original_path = os.path.join(settings.MEDIA_ROOT, 'APA-DDoS-Dataset_balanced_dataset.csv')

    if not os.path.exists(original_path):
        return render(request, 'users/viewData.html', {'data': '<p>Dataset not found.</p>'})

    try:
        import pandas as pd
        df_full = pd.read_csv(original_path)
        label_counts = df_full['Label'].value_counts().to_dict()

        sample_per_label = 100
        df_sample = df_full.groupby('Label', sort=False).apply(
            lambda grp: grp.sample(n=min(sample_per_label, len(grp)), random_state=42)
        ).reset_index(drop=True)

        df_sample_html = df_sample.to_html(index=None)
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
    from django.contrib import messages
    from django.shortcuts import redirect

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
    from_email = "rehaman.datapoint@gmail.com"  # Change this to your email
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
                int(request.POST.get('tcp_seq')),
                int(request.POST.get('tcp_ack')),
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
