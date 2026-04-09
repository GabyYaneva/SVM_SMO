#define _CRT_SECURE_NO_WARNINGS

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include<time.h>



#define FEARTURE 3
#define MAX_SAMPLES 1000
#define MARGIN 1.0
#define ERR 0.0001
#define PASS_LIMIT 20

int realData;
double x[MAX_SAMPLES][FEARTURE];
double y[MAX_SAMPLES];
double alpha[MAX_SAMPLES];
double b;

double vec(int i, int j) {
	double sum = 0.0;
	for (int k = 0; k < FEARTURE; k++) {
		sum += x[i][k] * x[j][k];
	}
	return sum;
}

double decisition(int i) {
	double sum = 0.0;
	for (int j = 0; j < realData; j++) {
		sum += alpha[j] * y[j] * vec(i, j);
	}
	return sum + b;
}

void smo() {
	int passes = 0;
	while (passes < PASS_LIMIT)
	{
		int num_changed_alphas = 0;
		for (int  i = 0; i < realData; i++)
		{
			double Ei = decisition(i) - y[i];
			if ((y[i]*Ei<-ERR&&alpha[i]<MARGIN)||(y[i]*Ei>ERR&&alpha[i]>0))
			{
				int j = i;
				while (j == i) {
					j = rand() % realData;
				}
					double Ej = decisition(j) - y[j];
					double ai = alpha[i];
					double aj = alpha[j];
				
				double L, H;
				if (y[i]!=y[j])
				{
					L = fmax(0, aj - ai);
					H = fmin(MARGIN, MARGIN + aj - ai);
				}
				else
				{
					L = fmax(0, ai + aj - MARGIN);
					H = fmin(MARGIN, ai + aj);
				}

				if (L == H) continue;

				double eta = 2.0 * vec(i, j) - vec(i, i) - vec(j, j);
				if (eta >= 0) continue;
				aj = aj - (y[j] * (Ei - Ej)) / eta;
				if (aj > H) aj = H;
				else if (aj < L) aj = L;
				if (fabs(aj - alpha[j]) < ERR) continue;
				
				ai = ai + y[i] * y[j] * (alpha[j] - aj);

				double b1 = b - Ei - y[i] * (ai - alpha[i]) * vec(i, i) - y[j] * (aj - alpha[j]) * vec(i, j);
				double b2 = b - Ej - y[i] * (ai - alpha[i]) * vec(i, j) - y[j] * (aj - alpha[j]) * vec(j, j);
				if (0 < ai && ai < MARGIN) b = b1;
				else if (0 < aj && aj < MARGIN) b = b2;
				else b = (b1 + b2) / 2.0;

				alpha[i] = ai;
				alpha[j] = aj;
				num_changed_alphas++;
			}
		}		
		if (num_changed_alphas == 0) passes++;
		else passes = 0;
}
}

int predict(double* features) {
	double sum = 0.0;
	for (int i = 0; i < realData; i++) {
		sum += alpha[i] * y[i] * vec(i, -1); 
	}
	sum += b;
	return sum >= 0 ? 1 : -1;
}

void loadData(const char*myfile) 
{
	FILE* fp = fopen(myfile, "r");
	if (!fp)
	{
		perror("Can't open file");
	}
	printf("Loading data from %s...\n", myfile);
	char buffer[256];
	fgets(buffer, sizeof(buffer), fp); 
	realData = 0;
	while (fgets(buffer, sizeof(buffer), fp)) {
		printf("Raw line: [%s]", buffer);
		double a, b, c, d;
		int ret = sscanf(buffer, "%lf %lf %lf %lf", &a, &b, &c, &d);
		printf("Parsed: %d values\n", ret);
		if (ret == 4) {
			y[realData] = a;
			x[realData][0] = b;
			x[realData][1] = c;
			x[realData][2] = d;
			realData++;
		}
	}
	fclose(fp);
	printf("Loaded %d samples.\n", realData);
}

void normalizeData()
{
	for (int j = 0; j < FEARTURE; j++)
	{
		double min = x[0][j];
		double max = x[0][j];
		for (int i = 1; i < realData; i++)
		{
			if (x[i][j] < min) min = x[i][j];
			if (x[i][j] > max) max = x[i][j];
		}
		for (int i = 0; i < realData; i++)
		{
			x[i][j] = (x[i][j] - min) / (max - min);
		}
	}
}

void evaluateModel() {
	int correct = 0;
	for (int i = 0; i < realData; i++) {
		double prediction = decisition(i);
		if ((prediction >= 0 && y[i] == 1) || (prediction < 0 && y[i] == -1)) {
			correct++;
		}
	}
	double accuracy = (double)correct / realData * 100.0;
	printf("Model Accuracy: %.2f%%\n", accuracy);
}

int main() {
	srand((unsigned int)time(NULL));
	loadData("C:\\Users\\USER\\Desktop\\ИИ-проект\\SVM_SMO\\data.txt");
	normalizeData();

	int trainSize = (int)(realData * 0.8);
	int testSize = realData - trainSize;

	int indexes[MAX_SAMPLES];
	for (int  i = 0; i < realData; i++)
	{
		indexes[i] = i;
	}
	for (int i = 0; i < realData; i++)
	{
		int j = rand() % realData;
		int temp = indexes[i];
		indexes[i] = indexes[j];
		indexes[j] = temp;
	}

	double xTrain[MAX_SAMPLES][FEARTURE];
	double yTrain[MAX_SAMPLES];
	double xTest[MAX_SAMPLES][FEARTURE];
	double yTest[MAX_SAMPLES];

	for (int i = 0; i < trainSize; i++)
	{
		int idx = indexes[i];
		yTrain[i] = y[idx];
		for (int j = 0; j < FEARTURE; j++)
		{
			xTrain[i][j] = x[idx][j];
		}
	}

	for (int  i = 0; i < testSize; i++)
	{
		int idx = indexes[i + trainSize];
		yTest[i] = y[idx];
		for (int j = 0; j < FEARTURE; j++)
		{
			xTest[i][j] = x[idx][j];
		}
	}

	realData = trainSize;
	for (int i = 0; i < trainSize; i++)
	{
		y[i] = yTrain[i];
		for (int j = 0; j < FEARTURE; j++)
		{
			x[i][j] = xTrain[i][j];
		}
	}

	smo();

	int correct = 0;
	for (int i = 0; i < testSize; i++) {
		double sum = 0.0;
		for (int j = 0; j < trainSize; j++) {
			sum += alpha[j] * y[j] * vec(j, -1);
		}
		sum += b;
		int predictedClass = sum >= 0 ? 1 : -1;
		if (predictedClass == yTest[i]) {
			correct++;
		}
	}

	double accuracy = (double)correct / testSize * 100.0;
	printf("Test Set Accuracy: %.2f%%\n", accuracy);

	
	return 0;
}
