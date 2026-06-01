% --- Завдання 1: Генерація 48 векторів (6 кластерів) ---
centers = [2 2; 2 8; 5 5; 8 2; 8 8; 5 2]'; % Центри кластерів
std_dev = 0.4; % Середньоквадратичне відхилення
points_per_cluster = 8;
data = [];

for i = 1:6
    % Створюємо хмару точок навколо кожного центру
    cluster_points = centers(:, i) + std_dev * randn(2, points_per_cluster);
    data = [data, cluster_points];
end

% Візуалізація початкових даних
figure;
plot(data(1,:), data(2,:), 'k+', 'MarkerSize', 7);
hold on;
grid on;
title('Вхідні дані та процес навчання нейронів');
xlabel('X1'); ylabel('X2');

% --- Завдання 2: Формування конкурентного шару Кохонена ---
net = competlayer(6);
net.trainParam.epochs = 5; % Встановлюємо крок у 5 епох

% --- Завдання 3: Навчання з візуалізацією кожні 5 епох ---
colors = jet(10); % Кольори для різних етапів навчання
for i = 1:10
    net = train(net, data); % Навчаємо 5 епох
    
    % Отримуємо поточні позиції нейронів (ваги)
    weights = net.IW{1}; 
    
    % Відображаємо нейрони на графіку
    plot(weights(:,1), weights(:,2), 'o', 'MarkerSize', 10, ...
        'MarkerEdgeColor', colors(i,:), 'LineWidth', 2, ...
        'DisplayName', ['Епоха ' num2str(i*5)]);
    pause(0.5); % Пауза для наочності
end
legend('Дані', '5 епох', '10 епох', '15 епох', '20 епох', '25 епох');

% Тестові вектори. Завдання 4
test_data = [3 3; 7 7; 5 1; 2 9]'; 

% Моделювання
outputs = net(test_data);

% Конвертація виходу в індекси кластерів
cluster_indices = vec2ind(outputs);

% Виведення результатів
disp('Тестові точки:');
disp(test_data);
disp('Призначені кластери:');
disp(cluster_indices);

% Відобразимо тестові точки на графіку червоними зірочками
plot(test_data(1,:), test_data(2,:), 'r*', 'MarkerSize', 12, 'LineWidth', 2);

% --- Завдання 5: Підбір топології карти SOM ---

% Варіант А: Гексагональна топологія 2x3 (6 нейронів)
net_hex = selforgmap([2 3], 100, 3, 'hextop');
net_hex = train(net_hex, data);

% Варіант Б: Прямокутна топологія 2x3
net_grid = selforgmap([2 3], 100, 3, 'gridtop');
net_grid = train(net_grid, data);

% Візуалізація результатів (відкриються окремі вікна)
plotsompos(net_hex, data); title('Гексагональна топологія [2 3]');
plotsompos(net_grid, data); title('Прямокутна топологія [2 3]');

% Додатковий аналіз: відстані між сусідніми нейронами
plotsomnd(net_hex); % Матриця відстаней



% --- Завдання 6: Підготовка 3D даних (24 вектори, 4 кластери) ---
PR = [0 10; 0 10; 0 10]; % Діапазон центрів 
clusters_num = 4;        % Кількість груп 
points_num = 6;          % Точок у кластері (4*6 = 24 вектори) 
std_dev_3d = 0.8;        % Задане відхилення 

% Ручна генерація (заміна nngenc)
rng(1); % Для відтворюваності результату
% Створюємо 4 випадкові центри в діапазоні [0 10]
centers_3d = PR(:,1) + (PR(:,2) - PR(:,1)) .* rand(3, clusters_num);
data_3d = [];

for i = 1:clusters_num
    % Навколо кожного центру генеруємо хмару точок
    cluster = centers_3d(:, i) + std_dev_3d * randn(3, points_num);
    data_3d = [data_3d, cluster];
end

% Візуалізація у 3D 
figure;
plot3(data_3d(1,:), data_3d(2,:), data_3d(3,:), 'b.', 'MarkerSize', 20);
grid on;
title('Розподіл 24 тривимірних векторів (4 кластери)');
xlabel('X1'); ylabel('X2'); zlabel('X3');

% --- Завдання 7: Підбір топології для 3D даних  ---
% Спробуємо розмір 2x2 (4 нейрони) з гексагональною топологією
net_3d = selforgmap([2 2], 100, 3, 'hextop');
net_3d = train(net_3d, data_3d);

% Візуалізація результатів кластеризації 3D
plotsompos(net_3d, data_3d); 
title('SOM Weight Positions (3D Data)');

% Перевірка "влучань" (hits)
plotsomhits(net_3d, data_3d);

