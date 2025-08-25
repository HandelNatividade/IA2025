%% REDE NEURAL SUPERVISIONADA PARA RECONHECIMENTO DE DÍGITOS (0-9)
% Este script cria, treina e avalia uma rede neural para reconhecer dígitos
% de um display de 7 segmentos.
%
% Requisitos Atendidos:
% 1. Rede com 9 saídas para 10 dígitos (0-9).
% 2. Comparação entre os métodos de treinamento Batch e SGD.
% 3. Apresentação das saídas desejadas vs. saídas reais.
% 4. Exibição dos pesos finais da rede.

% --- Limpeza do Ambiente ---
clear;
clc;
close all;

%% 1. DEFINIÇÃO DOS DADOS DE ENTRADA E SAÍDA

% --- Matriz de Entrada (Inputs) ---
% Cada coluna representa um dígito (de 0 a 9).
% Cada linha corresponde a um segmento do display (a, b, c, d, e, f, g).
% Valor 1 = segmento aceso, 0 = segmento apagado.
%       Dígitos:  0  1  2  3  4  5  6  7  8  9
inputs = [
    %a  b  c  d  e  f  g
      1, 1, 1, 1, 1, 1, 0;  % Dígito 0
      0, 1, 1, 0, 0, 0, 0;  % Dígito 1
      1, 1, 0, 1, 1, 0, 1;  % Dígito 2
      1, 1, 1, 1, 0, 0, 1;  % Dígito 3
      0, 1, 1, 0, 0, 1, 1;  % Dígito 4
      1, 0, 1, 1, 0, 1, 1;  % Dígito 5
      1, 0, 1, 1, 1, 1, 1;  % Dígito 6
      1, 1, 1, 0, 0, 0, 0;  % Dígito 7
      1, 1, 1, 1, 1, 1, 1;  % Dígito 8
      1, 1, 1, 1, 0, 1, 1;  % Dígito 9
]'; % Transposta para ter 7 linhas e 10 colunas

% --- Matriz de Saídas Desejadas (Targets) com 9 neurônios ---
% Para acomodar 10 dígitos em 9 saídas, usamos uma codificação específica.
% - Dígitos 0 a 7: Codificação "one-hot", onde o neurônio correspondente é 1.
% - Dígito 8: O último neurônio (9º) é ativado.
% - Dígito 9: Uma combinação única, [1 0 0 0 0 0 0 0 1], é usada.
targets = zeros(9, 10);
for i = 1:8 % Dígitos 0 a 7
    targets(i, i) = 1;
end
targets(9, 9) = 1; % Dígito 8
targets([1, 9], 10) = 1; % Dígito 9

disp('--- DADOS DE ENTRADA E SAÍDA ---');
disp('Matriz de Entradas (7 segmentos x 10 dígitos):');
disp(inputs);
disp('Matriz de Saídas Desejadas (9 neurônios x 10 dígitos):');
disp(targets);


%% 2. TREINAMENTO COM MÉTODO BATCH (GRADIENTE DESCENDENTE EM LOTE)

fprintf('\n--- INICIANDO TREINAMENTO: MÉTODO BATCH ---\n');

% Criação da Rede Neural Feed-Forward
% Usaremos uma camada oculta com 15 neurônios.
hiddenLayerSize = 15;
net_batch = feedforwardnet(hiddenLayerSize);

% Configuração dos parâmetros de treinamento
net_batch.divideParam.trainRatio = 1.0; % Usar todos os dados para treino
net_batch.divideParam.valRatio = 0.0;   % Sem dados de validação
net_batch.divideParam.testRatio = 0.0;  % Sem dados de teste

% Definir o algoritmo de treinamento para Gradiente Descendente em Lote
net_batch.trainFcn = 'traingd';

% Parâmetros do algoritmo
net_batch.trainParam.epochs = 7000;      % Número máximo de épocas
net_batch.trainParam.goal = 1e-6;        % Critério de parada (erro mínimo)
net_batch.trainParam.lr = 0.05;          % Taxa de aprendizado (learning rate)
net_batch.trainParam.showWindow = true; % Mostrar janela de treinamento

% Treinamento da rede
[net_batch, tr_batch] = train(net_batch, inputs, targets);

disp('Treinamento Batch concluído.');


%% 3. TREINAMENTO COM MÉTODO GRADIENTE DESCENDENTE ESTOCÁSTICO (SGD)

fprintf('\n--- INICIANDO TREINAMENTO: MÉTODO SGD ---\n');

% Criação de uma nova rede com a mesma arquitetura
net_sgd = feedforwardnet(hiddenLayerSize);
net_sgd = configure(net_sgd, inputs, targets);
% Configuração dos parâmetros
net_sgd.divideParam.trainRatio = 1.0;
net_sgd.divideParam.valRatio = 0.0;
net_sgd.divideParam.testRatio = 0.0;

% Para simular o SGD, usaremos a função 'adapt' em um laço,
% atualizando os pesos após a apresentação de cada amostra.
num_epochs_sgd = 7000;
num_samples = size(inputs, 2);
mse_sgd_history = zeros(1, num_epochs_sgd);

% Configurar taxa de aprendizado para 'adapt'
net_sgd.inputWeights{1,1}.learnParam.lr = 0.05;
net_sgd.layerWeights{2,1}.learnParam.lr = 0.05;
net_sgd.biases{1}.learnParam.lr = 0.05;
net_sgd.biases{2}.learnParam.lr = 0.05;

disp('Treinando com SGD (pode demorar um pouco)...');
for epoch = 1:num_epochs_sgd
    % Embaralhar a ordem das amostras a cada época
    idx = randperm(num_samples);
    
    % Apresentar cada amostra individualmente para a rede
    for i = 1:num_samples
        sample_input = inputs(:, idx(i));
        sample_target = targets(:, idx(i));
        [net_sgd, ~, ~] = adapt(net_sgd, sample_input, sample_target);
    end
    
    % Calcular e armazenar o erro (MSE) para esta época
    y_sgd = net_sgd(inputs);
    mse_sgd_history(epoch) = mse(targets, y_sgd);
    
    % Critério de parada
    if mse_sgd_history(epoch) < 1e-6
        mse_sgd_history = mse_sgd_history(1:epoch); % Remover zeros não utilizados
        fprintf('Convergência atingida na época %d.\n', epoch);
        break;
    end
    
    % Exibir progresso
    if mod(epoch, 500) == 0
        fprintf('Época %d/%d, MSE: %f\n', epoch, num_epochs_sgd, mse_sgd_history(epoch));
    end
end
disp('Treinamento SGD concluído.');


%% 4. ANÁLISE E COMPARAÇÃO DOS RESULTADOS

% --- Item 1: Comparação de Desempenho (Médias dos Erros) ---
mean_error_batch = mean(tr_batch.perf);
mean_error_sgd = mean(mse_sgd_history);

fprintf('\n\n--- COMPARAÇÃO DE DESEMPENHO ---\n');
fprintf('Média do Erro de Treinamento (Batch): %.8f\n', mean_error_batch);
fprintf('Média do Erro de Treinamento (SGD):   %.8f\n', mean_error_sgd);

% Plotar a curva de aprendizado
figure;
plot(tr_batch.epoch, tr_batch.perf, 'b-', 'LineWidth', 2);
hold on;
plot(1:length(mse_sgd_history), mse_sgd_history, 'r--', 'LineWidth', 2);
title('Curva de Aprendizado (MSE por Época)');
xlabel('Época');
ylabel('Erro Médio Quadrático (MSE)');
legend('Batch', 'SGD');
grid on;
set(gca, 'YScale', 'log'); % Usar escala logarítmica para melhor visualização

% --- Item 2: Saídas Desejadas vs. Saídas Reais ---
outputs_batch = net_batch(inputs);
outputs_sgd = net_sgd(inputs);

fprintf('\n\n--- SAÍDAS DESEJADAS VS. SAÍDAS REAIS (REDE BATCH) ---\n');
for i = 1:10
    fprintf('Dígito: %d\n', i-1);
    fprintf('  Saída Desejada: '); fprintf('%d    ', targets(:, i)'); fprintf('\n');
    fprintf('  Saída Real    : '); fprintf('%.4f ', outputs_batch(:, i)'); fprintf('\n\n');
end

fprintf('\n\n--- SAÍDAS DESEJADAS VS. SAÍDAS REAIS (REDE SGD) ---\n');
for i = 1:10
    fprintf('Dígito: %d\n', i-1);
    fprintf('  Saída Desejada: '); fprintf('%d    ', targets(:, i)'); fprintf('\n');
    fprintf('  Saída Real    : '); fprintf('%.4f ', outputs_sgd(:, i)'); fprintf('\n\n');
end


% --- Item 3: Pesos Finais da Rede Treinada ---
fprintf('\n\n--- PESOS FINAIS DA REDE (BATCH) ---\n');
disp('Pesos - Entrada para Camada Oculta (IW{1,1}):');
disp(net_batch.IW{1,1});
disp('Pesos - Camada Oculta para Saída (LW{2,1}):');
disp(net_batch.LW{2,1});
disp('Bias - Camada Oculta (b{1}):');
disp(net_batch.b{1});
disp('Bias - Camada de Saída (b{2}):');
disp(net_batch.b{2});

fprintf('\n\n--- PESOS FINAIS DA REDE (SGD) ---\n');
disp('Pesos - Entrada para Camada Oculta (IW{1,1}):');
disp(net_sgd.IW{1,1});
disp('Pesos - Camada Oculta para Saída (LW{2,1}):');
disp(net_sgd.LW{2,1});
disp('Bias - Camada Oculta (b{1}):');
disp(net_sgd.b{1});
disp('Bias - Camada de Saída (b{2}):');
disp(net_sgd.b{2});
