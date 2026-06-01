% --- Остаточний виправлений скрипт порівняльного аналізу ---
rng(42); % Фіксуємо генератор для абсолютної стабільності при перезапусках

% 1. Створюємо ОДИН спільний набір даних для всіх тестів (6 реальних кластерів)
true_clusters = 6;
points_per_cluster = 12;
centers = 15 * rand(2, true_clusters);
shared_data = [];
for i = 1:true_clusters
    cluster_points = centers(:, i) + 0.4 * randn(2, points_per_cluster);
    shared_data = [shared_data, cluster_points];
end

cluster_options = [4, 6, 8];
errors_all = zeros(1, length(cluster_options));
dead_neurons_all = zeros(1, length(cluster_options));
times_all = zeros(1, length(cluster_options));

% 2. Тестуємо різні архітектури на ОДНІЙ вибірці
for idx = 1:length(cluster_options)
    K = cluster_options(idx);
    
    if K == 4
        dim = [2 2];
    elseif K == 6
        dim = [2 3];
    else
        dim = [2 4];
    end
    
    net = selforgmap(dim, 200, 3, 'hextop');
    net.trainParam.showWindow = false;
    
    % Вимірюємо чистий час без урахування завантаження функцій
    tic;
    [net, tr] = train(net, shared_data);
    times_all(idx) = toc;
    
    % Збір аналітики щодо попадань (Hits) та пошук мертвих нейронів
    outputs = net(shared_data);
    hits = sum(outputs, 2); 
    dead_neurons_all(idx) = sum(hits == 0); % Скільки нейронів мають 0 хітів
    
    % Розрахунок помилки квантування (Втрат стиснення)
    classes = vec2ind(outputs);
    wts = net.IW{1};
    total_distortion = 0;
    for j = 1:size(shared_data, 2)
        neuron_idx = classes(j);
        neuron_weight = wts(neuron_idx, :);
        total_distortion = total_distortion + sum((shared_data(:, j)' - neuron_weight).^2);
    end
    errors_all(idx) = total_distortion / size(shared_data, 2);
end

% 3. Візуалізація результатів у вигляді трьох порівняльних діаграм
figure('Name', 'Комплексний аналіз топологій карти Кохонена', 'NumberTitle', 'off');

subplot(1,3,1);
bar(cluster_options, errors_all, 'FaceColor', [0.2 0.6 0.8]);
title('Помилка квантування (Втрати)');
xlabel('Розмірність сітки'); ylabel('Середній квадрат помилки'); grid on;

subplot(1,3,2);
bar(cluster_options, dead_neurons_all, 'FaceColor', [0.8 0.3 0.3]);
title('Кількість "мертвих" нейронів');
xlabel('Розмірність сітки'); ylabel('Кількість нейронів з 0 хітів'); grid on;

subplot(1,3,3);
bar(cluster_options, times_all, 'FaceColor', [0.3 0.7 0.3]);
title('Чиста швидкість навчання');
xlabel('Розмірність сітки'); ylabel('Час обчислень (сек)'); grid on;