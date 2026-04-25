clc;clear all;close all

% Loading Data
wavelengthsdata = load('waveLengths.mat');
wavelengths = wavelengthsdata.waveLengths;
intensitiesdata = load('all_intensities.mat');
intensity = intensitiesdata.flux;
all_ydata = load('all_y.mat');
ally = all_ydata.y;
namedata = load('names.mat');
names = namedata.names;
names2 = {'Cluster1', 'Cluster2', 'Cluster3', 'Cluster4'};
markers = {'o', '+', '*', '.', 'x', 's', 'd', '^', 'v', '>', '<', 'p', 'h', 'o', '+', '*', 's', 'd', '^'};

%Plotting intensity vs. frequency
figure('Name', 'Unfiltered Intensities', 'Position', [100, 100, 1200, 800])

for i = 1:19
    % Sorting the Satellites
    temp = find(ally == i);
    sat_data = intensity(temp,:);

    subplot(7, 3, i)
    plot(wavelengths(:, i), transpose(sat_data))
    title(names{i})
    xlim([400, 1000])
    grid on
end

% Moving Average Filtering
intensityf = movmean(intensity, 20);
figure('Name', 'Filtered Intensities', 'Position', [100, 100, 1200, 800])
for i = 1:19
    %Sorting
    temp = find(ally == i);
    sat_data = intensityf(temp,:);

    subplot(7, 3, i)
    plot(wavelengths(:, i), transpose(sat_data))
    title(names{i})
    xlim([400, 1000])
    grid on
end

%Normalizing Data and PCA
[intensityf_norm, mu, sigma] = normalize(intensityf);
[coeff, score, latent, tsquared, explained] = pca(intensityf_norm);

%Plotting First 3 PC
figure(3)
hold on; grid on

for i = 1:19
    temp = find(ally == i);
    scatter3(score(temp, 1), score(temp, 2), score(temp, 3), markers{i}, 'DisplayName', names{i});
end

xlabel(sprintf('Principal Component 1 (%f)', explained(1)));
ylabel(sprintf('Principal Component 2 (%f)', explained(2)));
zlabel(sprintf('Principal Component 3 (%f)', explained(3)));
legend('Location', 'eastoutside');
view(3);
xlim([-60, 40])
ylim([-30, 20])
zlim([-30, 30])

figure(4)
plot(explained(1:20), 'LineWidth', 2)
grid on
ylim([0, 100])
xlabel('Principle Component Number')
ylabel('% of Explained Variance')
title('Scree Plot for the First 20 Principle Components')

% Plotting PC vs. Frequency
figure('Name', 'PCA Coefficients vs. Wavelengths', 'Position', [100, 100, 1200, 800])
subplot(3,1,1)
bar(wavelengths, coeff(:,1), 'EdgeColor', 'none', 'FaceColor', 'b')
ylabel('PCA Coefficients')
xlabel('wavelengths (nm)')
title('Principle Component 1')
grid on
subplot(3,1,2)
bar(wavelengths, coeff(:,2), 'EdgeColor', 'none', 'FaceColor', 'b')
ylabel('PCA Coefficients')
xlabel('wavelengths (nm)')
title('Principle Component 2')
grid on
subplot(3,1,3)
bar(wavelengths, coeff(:,3), 'EdgeColor', 'none', 'FaceColor', 'b')
ylabel('PCA Coefficients')
xlabel('wavelengths (nm)')
title('Principle Component 3')
grid on

Znew = score(:, 1:3) * transpose(coeff(:, 1:3));
Xnew = (Znew .* sigma) + mu;

figure('Name', 'PCA Reconstruction VS. Original', 'Position', [100, 100, 1200, 800])
for i = 1:19
    %Sorting
    temp = find(ally == i);
    sat_data = intensityf(temp,:);
    sat_data2 = Xnew(temp,:);

    subplot(7, 3, i)
    plot(wavelengths(:, i), transpose(sat_data), 'LineWidth', 1.5)
    hold on
    plot(wavelengths(:, i), transpose(sat_data2),'--', 'LineWidth', 1.5)
    title(names{i})
    xlim([400, 1000])
    grid on
end

% Cluster Analysis
X_cluster = score(:, 1:3);

for k = 3:20
    rng('default');
    
    cluster = kmeans(X_cluster, k);
    silhouettevals = silhouette(X_cluster, cluster);
    silhouetteavg(k) = mean(silhouettevals);
end

figure(7)
bar(silhouetteavg)
title('Silhouette Score Vs. Number of Clusters')
xlabel('Number of Clusters')
ylabel('Average Silhouette Score')
grid on

%optimal k is 4
rng('default');

cluster2 = kmeans(X_cluster, 4);

figure(8)
for i = 1:4
    temp = find(cluster2 == i);
    scatter3(X_cluster(temp, 1), X_cluster(temp, 2), X_cluster(temp, 3), 50, markers{i}, 'DisplayName', names2{i})
    hold on
end

xlabel('Feature 1');
ylabel('Feature 2');
zlabel('Feature 3');
legend('Location', 'eastoutside');
view(3);
xlim([-60, 40])
ylim([-30, 20])
zlim([-30, 30])

% Cluster Table
cluster_counts = zeros(19, 4);

for i = 1:19
    temp = find(ally == i);
    sat_clusters = cluster2(temp);
    
    for j = 1:4
        cluster_counts(i, j) = sum(sat_clusters == j);
    end
end

cluster_table = array2table(cluster_counts, 'RowNames', names, 'VariableNames', names2);
disp(cluster_table);