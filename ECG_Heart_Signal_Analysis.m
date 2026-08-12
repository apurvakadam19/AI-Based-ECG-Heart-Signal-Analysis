clc;
clear;
close all;

% AI-Based ECG / Heart Signal Analysis
% MATLAB + DSP + Machine Learning

disp('ECG Heart Signal Analysis Project');
disp('Project Started Successfully');

%% STEP 2 - Generate Sample ECG Signal

Fs = 360;                  % Sampling frequency
t = 0:1/Fs:10;             % 10 seconds

% Create ECG-like signal using Gaussian pulses
heartRate = 72;            % Heart rate in BPM
beatInterval = 60/heartRate;

ecgSignal = zeros(size(t));

for beat = 0:beatInterval:10

    % P wave
    ecgSignal = ecgSignal + ...
        0.15*exp(-((t-(beat+0.20))/0.04).^2);

    % Q wave
    ecgSignal = ecgSignal - ...
        0.20*exp(-((t-(beat+0.36))/0.015).^2);

    % R wave
    ecgSignal = ecgSignal + ...
        1.00*exp(-((t-(beat+0.40))/0.012).^2);

    % S wave
    ecgSignal = ecgSignal - ...
        0.30*exp(-((t-(beat+0.44))/0.018).^2);

    % T wave
    ecgSignal = ecgSignal + ...
        0.30*exp(-((t-(beat+0.65))/0.08).^2);
end

% Display ECG signal
figure;
plot(t, ecgSignal);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Original ECG Signal');
grid on;
%% STEP 3 - Add Noise to ECG Signal

% Generate 50 Hz power-line noise
powerLineNoise = 0.20 * sin(2*pi*50*t);

% Generate random noise
randomNoise = 0.08 * randn(size(t));

% Combine ECG signal with noise
noisyECG = ecgSignal + powerLineNoise + randomNoise;

% Plot noisy ECG signal
figure;
plot(t, noisyECG);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Noisy ECG Signal');
grid on;
%% STEP 4 - ECG Signal Filtering

% Define filter limits
lowCutoff = 0.5;       % Lower cutoff frequency
highCutoff = 40;       % Upper cutoff frequency

% Design Butterworth Bandpass Filter
filterOrder = 4;

[b, a] = butter(filterOrder, ...
    [lowCutoff highCutoff]/(Fs/2), 'bandpass');

% Apply filter to noisy ECG
filteredECG = filtfilt(b, a, noisyECG);

% Plot filtered ECG
figure;
plot(t, filteredECG);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Filtered ECG Signal');
grid on;
%% STEP 5 - Compare ECG Signals

figure;

subplot(3,1,1);
plot(t, ecgSignal);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Original ECG Signal');
grid on;

subplot(3,1,2);
plot(t, noisyECG);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Noisy ECG Signal');
grid on;

subplot(3,1,3);
plot(t, filteredECG);
xlabel('Time (seconds)');
ylabel('Amplitude');
title('Filtered ECG Signal');
grid on;

sgtitle('ECG Signal Processing Comparison');
%% STEP 6 - R-Peak Detection

% Set minimum peak height
minPeakHeight = 0.5;

% Detect R-peaks
[peakValues, peakLocations] = findpeaks(filteredECG, ...
    'MinPeakHeight', minPeakHeight, ...
    'MinPeakDistance', round(0.5*Fs));

% Convert sample locations to time
peakTimes = t(peakLocations);

% Calculate RR intervals
RR_intervals = diff(peakTimes);

% Calculate average heart rate
averageRR = mean(RR_intervals);
heartRateBPM = 60 / averageRR;

% Display results
fprintf('Number of detected R-peaks: %d\n', length(peakLocations));
fprintf('Estimated Heart Rate: %.2f BPM\n', heartRateBPM);

% Plot R-peaks
figure;
plot(t, filteredECG);
hold on;
plot(peakTimes, peakValues, 'ro');
xlabel('Time (seconds)');
ylabel('Amplitude');
title('R-Peak Detection');
legend('Filtered ECG', 'Detected R-Peaks');
grid on;
hold off;
%% STEP 7 - ECG Feature Extraction

% Calculate ECG features

meanAmplitude = mean(filteredECG);
stdAmplitude = std(filteredECG);
maxAmplitude = max(filteredECG);
minAmplitude = min(filteredECG);

meanRR = mean(RR_intervals);

% Create feature vector
features = [meanAmplitude, ...
    stdAmplitude, ...
    maxAmplitude, ...
    minAmplitude, ...
    heartRateBPM, ...
    meanRR];

% Display extracted features
fprintf('\n--- ECG Extracted Features ---\n');
fprintf('Mean Amplitude    : %.4f\n', meanAmplitude);
fprintf('Standard Deviation: %.4f\n', stdAmplitude);
fprintf('Maximum Amplitude : %.4f\n', maxAmplitude);
fprintf('Minimum Amplitude : %.4f\n', minAmplitude);
fprintf('Heart Rate (BPM)  : %.2f\n', heartRateBPM);
fprintf('Mean RR Interval  : %.4f seconds\n', meanRR);
%% STEP 8 - Create Machine Learning Dataset

% Number of ECG samples
numSamples = 100;

% Initialize feature matrix
X = zeros(numSamples, 6);

% Initialize labels
Y = zeros(numSamples, 1);

for i = 1:numSamples

    % Random variation in ECG features
    meanAmp = meanAmplitude + 0.02*randn;
    stdAmp = stdAmplitude + 0.02*randn;
    maxAmp = maxAmplitude + 0.05*randn;
    minAmp = minAmplitude + 0.05*randn;

    % Generate normal and abnormal heart rates
    if i <= 50
        % Normal samples
        HR = 60 + 20*rand;
        RR = 60/HR;
        label = 0;
    else
        % Abnormal samples
        HR = 100 + 30*rand;
        RR = 60/HR;
        label = 1;
    end

    % Store features
    X(i,:) = [meanAmp, stdAmp, maxAmp, minAmp, HR, RR];

    % Store label
    Y(i) = label;
end

% Display dataset size
fprintf('\n--- Machine Learning Dataset ---\n');
fprintf('Total Samples: %d\n', size(X,1));
fprintf('Number of Features: %d\n', size(X,2));
fprintf('Normal Samples: %d\n', sum(Y == 0));
fprintf('Abnormal Samples: %d\n', sum(Y == 1));
%% STEP 8 - Create Machine Learning Dataset

% Number of ECG samples
numSamples = 100;

% Initialize feature matrix
X = zeros(numSamples, 6);

% Initialize labels
Y = zeros(numSamples, 1);

for i = 1:numSamples

    % Random variation in ECG features
    meanAmp = meanAmplitude + 0.02*randn;
    stdAmp = stdAmplitude + 0.02*randn;
    maxAmp = maxAmplitude + 0.05*randn;
    minAmp = minAmplitude + 0.05*randn;

    % Generate normal and abnormal heart rates
    if i <= 50
        % Normal samples
        HR = 60 + 20*rand;
        RR = 60/HR;
        label = 0;
    else
        % Abnormal samples
        HR = 100 + 30*rand;
        RR = 60/HR;
        label = 1;
    end

    % Store features
    X(i,:) = [meanAmp, stdAmp, maxAmp, minAmp, HR, RR];

    % Store label
    Y(i) = label;
end

% Display dataset size
fprintf('\n--- Machine Learning Dataset ---\n');
fprintf('Total Samples: %d\n', size(X,1));
fprintf('Number of Features: %d\n', size(X,2));
fprintf('Normal Samples: %d\n', sum(Y == 0));
fprintf('Abnormal Samples: %d\n', sum(Y == 1));
%% STEP 9 - Split Dataset into Training and Testing

% Set random seed for reproducibility
rng(1);

% Total number of samples
N = size(X,1);

% Generate random indices
randomIndices = randperm(N);

% 80% for training
numTrain = round(0.8 * N);

trainIndices = randomIndices(1:numTrain);
testIndices = randomIndices(numTrain+1:end);

% Create training dataset
X_train = X(trainIndices,:);
Y_train = Y(trainIndices);

% Create testing dataset
X_test = X(testIndices,:);
Y_test = Y(testIndices);

% Display dataset information
fprintf('\n--- Training and Testing Dataset ---\n');
fprintf('Training Samples: %d\n', size(X_train,1));
fprintf('Testing Samples : %d\n', size(X_test,1));
%% STEP 10 - Train Machine Learning Classifier

% Train Decision Tree model
ML_Model = fitctree(X_train, Y_train);

% Display trained model
disp('Machine Learning Model Trained Successfully');

% Predict testing data
Y_pred = predict(ML_Model, X_test);

% Calculate classification accuracy
accuracy = sum(Y_pred == Y_test) / length(Y_test) * 100;

% Display accuracy
fprintf('\n--- Machine Learning Results ---\n');
fprintf('Classification Accuracy: %.2f%%\n', accuracy);
%% STEP 11 - Confusion Matrix

figure;

confusionchart(Y_test, Y_pred);

title('ECG Classification - Confusion Matrix');
%% STEP 12 - Calculate Performance Metrics

% Convert predictions and actual values to logical
actual = Y_test == 1;
predicted = Y_pred == 1;

% Calculate confusion matrix values
TP = sum(actual & predicted);
TN = sum(~actual & ~predicted);
FP = sum(~actual & predicted);
FN = sum(actual & ~predicted);

% Calculate performance metrics
accuracy = (TP + TN) / (TP + TN + FP + FN) * 100;

precision = TP / (TP + FP) * 100;

recall = TP / (TP + FN) * 100;

f1Score = 2 * (precision * recall) / (precision + recall);

% Display results
fprintf('\n--- Model Performance ---\n');
fprintf('Accuracy : %.2f%%\n', accuracy);
fprintf('Precision: %.2f%%\n', precision);
fprintf('Recall   : %.2f%%\n', recall);
fprintf('F1-Score : %.2f%%\n', f1Score);
%% STEP 13 - Model Performance Visualization

metrics = [accuracy, precision, recall, f1Score];
metricNames = {'Accuracy', 'Precision', 'Recall', 'F1-Score'};

figure;
bar(metrics);

set(gca, 'XTick', 1:4);
set(gca, 'XTickLabel', metricNames);

ylabel('Performance (%)');
xlabel('Evaluation Metrics');
title('Machine Learning Model Performance');

ylim([0 100]);
grid on;
%% STEP 14 - Final ECG Analysis Result

% Select one test sample
sampleNumber = 1;

% Get predicted class
predictedClass = Y_pred(sampleNumber);

fprintf('\n====================================\n');
fprintf('       FINAL ECG ANALYSIS\n');
fprintf('====================================\n');

fprintf('Estimated Heart Rate: %.2f BPM\n', heartRateBPM);

if predictedClass == 0
    fprintf('Predicted Condition : NORMAL\n');
else
    fprintf('Predicted Condition : ABNORMAL\n');
end

fprintf('====================================\n');

% Display final ECG signal
figure;
plot(t, filteredECG);
hold on;
plot(peakTimes, peakValues, 'ro');

xlabel('Time (seconds)');
ylabel('Amplitude');
title('Final ECG Analysis with R-Peaks');
legend('Filtered ECG', 'R-Peaks');
grid on;
hold off;
%% STEP 15 - Save Project Results

% Save important variables
save('ECG_Project_Results.mat', ...
    'Fs', 't', 'ecgSignal', 'noisyECG', 'filteredECG', ...
    'peakTimes', 'peakValues', 'heartRateBPM', ...
    'X', 'Y', 'X_train', 'Y_train', 'X_test', 'Y_test', ...
    'Y_pred', 'accuracy', 'precision', 'recall', 'f1Score');

% Save final ECG figure
saveas(gcf, 'Final_ECG_Analysis.png');

% Display completion message
fprintf('\n====================================\n');
fprintf(' ECG ANALYSIS PROJECT COMPLETED\n');
fprintf('====================================\n');
fprintf('Results saved successfully.\n');
fprintf('MAT-file: ECG_Project_Results.mat\n');
fprintf('Figure  : Final_ECG_Analysis.png\n');
fprintf('====================================\n');