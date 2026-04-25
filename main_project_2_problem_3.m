clc;clear all;close all

data = load('nonlinear_flow_data.mat');
X = data.X_noisy;
time = data.t;
labels = {'x_{1}', 'x_{2}', 'x_{3}', 'x_{4}'};
titles = {'State Variable: x_{1} (Position 1)', 'State Variable: x_{2} (Velocity 1)', 'State Variable: x_{3} (Position 2)', 'State Variable: x_{4} (Velocity 2)'};

figure(1)
scatter(X(1,:),X(2,:), 10, 'b', 'filled')
xlim([-2.5, 2.5])
ylim([-2.5, 2.5])
xlabel('x_{1} (Position)')
ylabel('x_{2} (Velocity)')
title('Phase Portrait: Oscillator 1')
grid on

figure(2)
scatter(X(3,:),X(4,:), 10, 'b', 'filled')
xlim([-4, 4])
ylim([-4, 4])
xlabel('x_{3} (Position)')
ylabel('x_{4} (Velocity)')
title('Phase Portrait: Oscillator 2')
grid on

figure(3)
for i = 1:4
    subplot(2,2,i)
    plot(time, X(i,:), 'LineWidth', 2)
    xlabel('Time (s)')
    ylabel(labels(i))
    title(titles(i))
end

grid on

%DMD: Taken from HW5 Code and repurposed
meanvals = mean(X, 2);
Xnew = X - meanvals;
X1 = Xnew(:, 1:end-1);
X2 = Xnew(:, 2:end);

% svd
[U1, S1, V1] = svd(X1, 'econ');
Unew = U1;
Snew = S1;
Vnew = V1;

A = transpose(Unew) * X2 * Vnew * inv(Snew);
[W, D] = eig(A);
E2 = diag(D);

%unit circle
theta = linspace(0, 2*pi, 100); 
x_circle = cos(theta);
y_circle = sin(theta);

phi = X2 * Vnew * inv(Snew) * W;
b = pinv(phi) * X1(:, 1);
bmag = abs(b);

% sorting modes
[bmag, sort_idx] = sort(bmag, 'descend');
E2 = E2(sort_idx);
phi = phi(:, sort_idx);
b = b(sort_idx);
E2mag = abs(E2);

phiDMD = phi;
E2DMD = E2;
bDMD = b;

% reconstruction
for t = 1:length(time)
    XDMD(:, t) = phi * ( b .* (E2 .^ (t - 1)));
end

XDMD = real(XDMD);
XDMD = XDMD + meanvals;

% Plotting
figure(4)
plot(x_circle, y_circle)
hold on
plot(E2, 'k*', 'MarkerSize', 8);
grid on
axis equal;
xlabel('Real')
ylabel('imaginary')
title('DMD Eigenvalues on Complex Plane')

figure('Name', 'DMD Reconstruction Vs. Original Data', 'Position', [100, 100, 1200, 800])
for i = 1:4
    subplot(2,2,i)
    plot(time, X(i,:), 'LineWidth', 2)
    hold on
    plot(time, XDMD(i,:), '--', 'LineWidth', 2)
    xlabel('Time (s)')
    ylabel(labels(i))
    title(titles(i))
    legend('Original Data', 'DMD Reconstruction', 'location', 'southoutside')
end

% Extended DMD
x1 = X(1,:);
x2 = X(2,:);
x3 = X(3,:);
x4 = X(4,:);
L = [x1; x2; x3; x4; x1.^2; x2.^2; x3.^2; x4.^2; x1.^3; x2.^3; x3.^3; x4.^3; x1.*x2; x1.*x3; x1.*x4; ...
     x2.*x3; x2.*x4; x3.*x4; x1.^2.*x2; x1.^2.*x3; x1.^2.*x4;x2.^2.*x1; x2.^2.*x3; x2.^2.*x4; x3.^2.*x1; x3.^2.*x2; x3.^2.*x4; ...
     x4.^2.*x1; x4.^2.*x2; x4.^2.*x3; x1.*x2.*x3; x1.*x2.*x4; x1.*x3.*x4; x2.*x3.*x4];

%EDMD
meanvals2 = mean(L, 2);
L = L - meanvals2;
L1 = L(:, 1:end-1);
L2 = L(:, 2:end);

% svd
[U2, S2, V2] = svd(L1, 'econ');
Unew2 = U2;
Snew2 = S2;
Vnew2 = V2;

A2 = transpose(Unew2) * L2 * Vnew2 * inv(Snew2);
[W2, D2] = eig(A2);
E3 = diag(D2);

%unit circle
theta = linspace(0, 2*pi, 100); 
x_circle = cos(theta);
y_circle = sin(theta);

phi2 = L2 * Vnew2 * inv(Snew2) * W2;
b2 = pinv(phi2) * L1(:, 1);
bmag2 = abs(b2);

% sorting modes
[bmag2, sort_idx] = sort(bmag2, 'descend');
E3 = E3(sort_idx);
phi2 = phi2(:, sort_idx);
b2 = b2(sort_idx);
E3mag = abs(E3);

phiDMD2 = phi2;
E3DMD = E3;
bDMD2 = b2;

% reconstruction
for t = 1:length(time)
    XDMD2(:, t) = phi2 * ( b2 .* (E3 .^ (t - 1)));
end

XDMD2 = real(XDMD2);
XDMD2 = XDMD2 + meanvals2;

% Plotting
figure(6)
plot(x_circle, y_circle)
hold on
plot(E3, 'k*', 'MarkerSize', 8);
grid on
axis equal;
xlabel('Real')
ylabel('imaginary')
title('DMD Eigenvalues on Complex Plane')

figure('Name', 'EDMD Reconstruction Vs. Original Data', 'Position', [100, 100, 1200, 800])
for i = 1:4
    subplot(2,2,i)
    plot(time, X(i,:), 'LineWidth', 2)
    hold on
    plot(time, XDMD2(i,:), '--', 'LineWidth', 2)
    xlabel('Time (s)')
    ylabel(labels(i))
    title(titles(i))
    legend('Original Data', 'EDMD Reconstruction', 'location', 'southoutside')
end

for i = 1:length(time)
    errorDMD(i) = norm(XDMD(:,i) - X(:,i));
    errorEDMD(i) = norm(XDMD2(1:4,i) - X(:,i));
end

figure(8)
semilogy(time, errorDMD, 'r')
hold on
semilogy(time, errorEDMD, 'b')
ylim([1e-1, 3.5])
ylabel('Log Reconstruction Error')
xlabel('Time (s)')
title('Reconstruction Error - Logarithmic Scale')
legend('DMD', 'EDMD', 'Location', 'southeast')