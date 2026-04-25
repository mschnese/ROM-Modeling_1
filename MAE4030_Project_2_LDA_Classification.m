clc;clear all;close all
rng('default')

% Loading Data
wavelengthsdata = load('waveLengths.mat');
wavelengths = wavelengthsdata.waveLengths;
intensitiesdata = load('all_intensities.mat');
intensity = intensitiesdata.flux;
all_ydata = load('all_y.mat');
ally = all_ydata.y;
namedata = load('names.mat');
names = namedata.names;

% Moving Average Filtering
intensityf = movmean(intensity, 20);

%partitioning data
c = cvpartition(ally, "HoldOut", 0.2); %holdout means no folds i.e. 1 random set for training and testing
trainIdx = training(c);
testIdx = test(c);

%distributing data to train and test matrixes
Xtrain = intensityf(trainIdx, :);
Xtest = intensityf(testIdx, :);

Ytrain = ally(trainIdx);
Ytest = ally(testIdx);


%normalizing data and PCA
[Xtrain_norm, mu, sigma] = normalize(Xtrain);
Xtest_norm = normalize(Xtest, 'center', mu, 'scale', sigma);

[coeff, score, latent, tsquared, explained] = pca(Xtrain_norm);

% LDA
Xtrain_pca = score(:, 1:3);
lda = fitcdiscr(Xtrain_pca, Ytrain);

Xtest_pca_full = Xtest_norm * coeff;
Xtest_pca = Xtest_pca_full(:, 1:3);

Ypred = predict(lda, Xtest_pca);
Ypredtrain = predict(lda, Xtrain_pca);

correct1 = sum(Ypred(:) == Ytest(:));
accuracy1 = (correct1 / length(Ytest)) * 100;

correct2 = sum(Ypredtrain(:) == Ytrain(:));
accuracy2 = (correct2 / length(Ytrain)) * 100;


fprintf('The LDA Classification Accuracy for Testing is: %.2f%%\n', accuracy1);
fprintf('The LDA Classification Accuracy for Training is: %.2f%%\n', accuracy2);

%Confusion Charts
figure(1)
cm = confusionchart(Ytest(:), Ypred(:));
xlabel('Predicted Class')
ylabel('True Class')
title('LDA Classification Testing')

figure(2)
cm2 = confusionchart(Ytrain(:), Ypredtrain(:));
xlabel('Predicted Class')
ylabel('True Class')
title('LDA Classification Training')