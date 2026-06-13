#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <cblas.h>
#define STB_DS_IMPLEMENTATION
#include "stb_ds.h"
//clear && gcc Backprop.B -lm -lopenblas -o m.o && ./m.o
#define Matrix_Index2D(x, y, cols) ((x) * (cols) + (y))
enum ParentTypeEnum{MATMUL_LEFT, MATMUL_RIGHT_TRANSPOSE,BIAS,LAYERNORM_INPUT,LAYERNORM_WEIGHT,LAYERNORM_BIAS, ACTIVATION, PARENT_TYPE_LENGTH};
enum ActivationTypeEnum{LEAKYRELU, SIGMOID,TANH,RELU,SILU,GELU, ACTIVATION_TYPE_LENGTH};
typedef float (*ActivationFunctionPointer)(float);
typedef struct computation_graph_struct *ComputationGraph;
typedef struct matrix_struct *Matrix;
struct matrix_struct
{
	int matrixIndex;
	int regularization;
	int activation;
	size_t rows;
	size_t cols;
	float *data;
	float *gradients;
	int *parentIndex;
	int *parentType;
};

struct computation_graph_struct
{
	Matrix *matrix;
	uint32_t rngState;
	size_t globalIndex;
};

float NextRandLCG(uint32_t *state)
{
	*state = (1664525 * (*state) + 1013904223);
	return (float)(*state) / (float)4294967296u;
}

void RandomMatrixLCG(int rows, int cols, uint32_t *seed, float low, float high, float *out)
{
	for(int i = 0; i < rows; i++)
	{
		for(int j = 0; j < cols; j++){int index = Matrix_Index2D(i,j,cols);float r = NextRandLCG(seed);out[index] = low + r * (high - low);}
	}
}

float LeakyReLU(float x){return (x > 0.0f) ? x : 0.01f * x;}
float Sigmoid(float x){return 1.0f / (1.0f + expf(-x));}
float Tanh(float x){return tanhf(x);}
float ReLU(float x){return (x > 0.0f) ? x : 0.0f;}
float SiLU(float x){return x / (1.0f + expf(-x));}
float GeLU(float x){const float sqrt_2_pi = 0.7978845608f; return 0.5f * x * (1.0f + tanhf(sqrt_2_pi * (x + 0.044715f * x * x * x)));}
ActivationFunctionPointer activationList[] ={LeakyReLU,Sigmoid,Tanh,ReLU,SiLU,GeLU};
int Graph_ApplyActivation(ComputationGraph graph, int Y, int X, int activationType)
{	//We apply the activation in place
	assert(X > - 1);assert(X < arrlen(graph->matrix));
	assert(Y > - 1);assert(Y < arrlen(graph->matrix));	
	assert(activationType > -1);assert(activationType < ACTIVATION_TYPE_LENGTH);
	assert(graph->matrix[X]->rows == graph->matrix[Y]->rows);
	assert(graph->matrix[X]->cols == graph->matrix[Y]->cols);
	int rows = graph->matrix[X]->rows;
	int cols = graph->matrix[X]->cols;
	arrput(graph->matrix[Y]->parentIndex,X);arrput(graph->matrix[Y]->parentType, ACTIVATION);
	graph->matrix[Y]->activation = activationType;
	for(int i = 0; i < rows; i++)
	{
		for(int j = 0; j < cols; j++)
		{
			int index = Matrix_Index2D(i,j,cols);
			graph->matrix[Y]->data[index] = activationList[activationType](graph->matrix[X]->data[index]);
		}
	}
}

typedef float (*ActivationDerivatives)(float);
float LeakyReLUDerivative(float x){return (x > 0.0f) ? 1.0f : 0.01f;}
float SigmoidDerivative(float x){float s = Sigmoid(x);return s * (1.0f - s);}
float ReLUDerivative(float x){return (x > 0.0f) ? 1.0f : 0.0f;}
float SiLUDerivative(float x){float s = Sigmoid(x);return s + x * s * (1.0f - s);}
float TanhDerivative(float x){float t = Tanh(x);return 1.0f - t * t;}
float GeLUDerivative(float x){
//https://github.com/karpathy/llm.c/blob/master/dev/cuda/gelu_backward.cu
#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)
float cube = 0.044715f * x * x * x;float tanh_arg = GELU_SCALING_FACTOR * (x + cube);float tanh_out = tanhf(tanh_arg);float coshf_out = coshf(tanh_arg);float sech_out = 1.0f / (coshf_out * coshf_out);float local_grad = 0.5f * (1.0f + tanh_out) + x * 0.5f * sech_out * GELU_SCALING_FACTOR * (1.0f + 3.0f * 0.044715f * x * x);
}
ActivationDerivatives activationDerivative[] ={LeakyReLUDerivative,SigmoidDerivative,TanhDerivative,ReLUDerivative,SiLUDerivative,GeLUDerivative};
int Graph_ActivationBackward(ComputationGraph graph, int Y, int X)
{	//Assume upstream gradient is stored in Y->gradient
	assert(X > - 1);assert(X < arrlen(graph->matrix));assert(Y > - 1);assert(Y < arrlen(graph->matrix));	
	assert(graph->matrix[Y]->activation > -1);assert(graph->matrix[Y]->activation < ACTIVATION_TYPE_LENGTH);
	assert(graph->matrix[X]->rows == graph->matrix[Y]->rows);assert(graph->matrix[X]->cols == graph->matrix[Y]->cols);
	int rows = graph->matrix[X]->rows;int cols = graph->matrix[X]->cols;int activationType = graph->matrix[Y]->activation;
	for(int i = 0; i < rows; i++)
	{
		for(int j = 0; j < cols; j++)
		{
			int index = Matrix_Index2D(i,j,cols);
			float dataX = graph->matrix[X]->data[index];
			float upstreamGradient = graph->matrix[Y]->gradients[index];
			float activation = activationDerivative[activationType](dataX);
			graph->matrix[X]->gradients[index] += activation * upstreamGradient;
		}
	}
}
Matrix CreateMatrix(size_t rows, size_t cols)
{
	Matrix matrix = malloc(sizeof(struct matrix_struct));
	matrix->matrixIndex = 0;
	matrix->activation  = -1;
	matrix->rows = rows;
	matrix->cols = cols;
	matrix->data = calloc(rows * cols, sizeof(float));
	matrix->gradients = calloc(rows * cols, sizeof(float));
	matrix->parentIndex = NULL;
	matrix->parentType  = NULL;
	return matrix;
}

void PrintFloatMatrix(int rows, int cols, float *matrix)
{
	for(int i = 0; i < rows; i++)
	{
		printf("[");
		for(int j = 0; j < cols; j++)
		{
			int index = Matrix_Index2D(i,j,cols);
			printf("%.5f, ", matrix[index]);
		}
		printf("]\n");
	}
	printf("\n");
}

void DestroyMatrix(Matrix matrix)
{
	arrfree(matrix->parentType);
	arrfree(matrix->parentIndex);
	free(matrix->data);
	free(matrix->gradients);
	free(matrix);	
}

ComputationGraph CreateComputationGraph(uint32_t rngState)
{
	ComputationGraph graph = malloc(sizeof(struct computation_graph_struct));
	graph->matrix = NULL;
	graph->globalIndex = -1;
	graph->rngState = rngState;
	return graph;	
}

void DestroyComputationGraph(ComputationGraph graph)
{
	for(size_t i = 0; i < arrlen(graph->matrix); i++)
	{
		DestroyMatrix(graph->matrix[i]);
	}
	arrfree(graph->matrix);
	free(graph);
}

int Graph_AppendRandomMatrix(ComputationGraph graph,size_t rows, size_t cols, float low, float high)
{
	Matrix matrix = CreateMatrix(rows, cols);
	RandomMatrixLCG(rows, cols, &(graph->rngState), low, high, matrix->data);
	arrput(graph->matrix, matrix);
	graph->globalIndex += 1;
	matrix->matrixIndex = graph->globalIndex;
	return graph->globalIndex;
}

void Graph_SetRandomGradient(ComputationGraph graph, int matrixIndex, float low, float high)
{
	assert(matrixIndex > - 1);assert(matrixIndex < arrlen(graph->matrix));
	RandomMatrixLCG(graph->matrix[matrixIndex]->rows, graph->matrix[matrixIndex]->cols, &(graph->rngState), low, high, graph->matrix[matrixIndex]->gradients);
}

int Graph_AppendZeroMatrix(ComputationGraph graph,size_t rows, size_t cols)
{
	Matrix matrix = CreateMatrix(rows, cols);
	arrput(graph->matrix, matrix);
	graph->globalIndex += 1;
	matrix->matrixIndex = graph->globalIndex;
	return graph->globalIndex;
}

void Graph_PrintMatrix(ComputationGraph graph, int matrixIndex, bool printDataMatrix, bool printGradientMatrix)
{
	assert(matrixIndex > - 1);assert(matrixIndex < arrlen(graph->matrix));
	if(printDataMatrix == true)
	{
		printf("Data:\n");
		PrintFloatMatrix(graph->matrix[matrixIndex]->rows, graph->matrix[matrixIndex]->cols, graph->matrix[matrixIndex]->data);
	}
	if(printGradientMatrix == true)
	{
		printf("Gradients:\n");
		PrintFloatMatrix(graph->matrix[matrixIndex]->rows, graph->matrix[matrixIndex]->cols, graph->matrix[matrixIndex]->gradients);
	}
}

//Arithmetic
void Graph_LinearLayer(ComputationGraph graph, int Y, int X, int WT, int B, bool hasBias)
{
	//Follows Pytorch Y = X * WT^T + B
	assert(Y > - 1);assert(Y < arrlen(graph->matrix));assert(X > - 1);assert(X < arrlen(graph->matrix));assert(WT > - 1);assert(WT < arrlen(graph->matrix));
	//Access weight like transposed matrix
	assert(graph->matrix[X]->rows == graph->matrix[Y]->rows);assert(graph->matrix[X]->cols == graph->matrix[WT]->cols);assert(graph->matrix[Y]->cols == graph->matrix[WT]->rows);
	int inputRows = graph->matrix[X]->rows;
	int inputCols = graph->matrix[X]->cols;
	int outputCols= graph->matrix[Y]->cols;
	float *input  = graph->matrix[X]->data;
	float *output = graph->matrix[Y]->data;    
	float *weight = graph->matrix[WT]->data; 
	arrput(graph->matrix[Y]->parentIndex,X);arrput(graph->matrix[Y]->parentType, MATMUL_LEFT);
	arrput(graph->matrix[Y]->parentIndex,WT);arrput(graph->matrix[Y]->parentType, MATMUL_RIGHT_TRANSPOSE);
	cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,inputRows,outputCols,inputCols,1.0f,input,inputCols,weight,inputCols,0.0f,output,outputCols);
	if(hasBias)
	{
		assert(B > - 1);assert(B < arrlen(graph->matrix));
		assert(graph->matrix[B]->cols == 1);
		assert(graph->matrix[B]->rows == outputCols);
		arrput(graph->matrix[Y]->parentIndex,B);arrput(graph->matrix[Y]->parentType, BIAS);
		float *bias  = graph->matrix[B]->data;  
		for(int WT = 0; WT < inputRows; WT++)
		{
			cblas_saxpy(outputCols, 1.0f, bias, 1, output + WT * outputCols, 1);
		}
	}
}

void Graph_LinearLayer_Backward(ComputationGraph graph,int dY,int X, int W, int B, bool hasBias)
{
	assert(dY > -1 && dY < arrlen(graph->matrix));assert(X  > -1 && X  < arrlen(graph->matrix));assert(W  > -1 && W  < arrlen(graph->matrix));
	int inputRows = graph->matrix[X]->rows; int inputCols  = graph->matrix[X]->cols;   int outputCols = graph->matrix[dY]->cols; 

	float *dY_data = graph->matrix[dY]->gradients;
	float *X_data  = graph->matrix[X]->data;float *W_data  = graph->matrix[W]->data;
	float *dX = graph->matrix[X]->gradients;float *dW = graph->matrix[W]->gradients;
	//Forward: Y = X * W^T
	//dX += dY * W
	cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,inputRows,inputCols,outputCols,1.0f,dY_data,outputCols,W_data, inputCols,1.0f,dX, inputCols);
	//dW += dY^T * X
	cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,outputCols,inputCols,inputRows,1.0f,dY_data, outputCols,X_data, inputCols,1.0f,dW, inputCols);
	//dB += sum over inputRows
	if(hasBias)
	{
		assert(B > -1 && B < arrlen(graph->matrix));
		assert(graph->matrix[B]->rows == outputCols);
		assert(graph->matrix[B]->cols == 1);
		float *dB = graph->matrix[B]->gradients;

		//Sum gradients across inputRows
		for(int b = 0; b < inputRows; b++)
		{
			cblas_saxpy(outputCols,1.0f,dY_data + b * outputCols,1,dB,1);
		}
	}
}

void Graph_LayerNorm(ComputationGraph graph, int Y, int X, int W, int B, bool hasBias)
{
	assert(Y > - 1);assert(Y < arrlen(graph->matrix));assert(X > - 1);assert(X < arrlen(graph->matrix));assert(W > - 1);assert(W < arrlen(graph->matrix));
	assert(graph->matrix[W]->rows == 1);assert(graph->matrix[W]->cols == graph->matrix[X]->cols); 
	float epsilon  = 1e-5;int rows  = graph->matrix[X]->rows;  int cols  = graph->matrix[X]->cols;  
	float *input   = graph->matrix[X]->data;float *output  = graph->matrix[Y]->data;float *weight  = graph->matrix[W]->data;float *bias    = NULL;
	arrput(graph->matrix[Y]->parentIndex,X);arrput(graph->matrix[Y]->parentType, LAYERNORM_INPUT);
	arrput(graph->matrix[Y]->parentIndex,W);arrput(graph->matrix[Y]->parentType, LAYERNORM_WEIGHT);
	if(hasBias == true)
	{
		assert(B > - 1);assert(B < arrlen(graph->matrix));assert(graph->matrix[B]->rows == 1);assert(graph->matrix[B]->cols == cols);
		bias  = graph->matrix[B]->data;
		arrput(graph->matrix[Y]->parentIndex,B);arrput(graph->matrix[Y]->parentType, LAYERNORM_BIAS);
	}
	for(int token = 0; token < rows; token++)
	{
		float tokenMean    = 0.0f;float tokenVariance = 0.0f;
		for(int col = 0; col < cols; col++){int index = token * cols + col;tokenMean += input[index];}tokenMean /= cols;
		for(int col = 0; col < cols; col++){int index = token * cols + col;float diff = input[index] - tokenMean;tokenVariance += diff * diff;}
		tokenVariance /= cols;
		float stdInverse = 1.0f / sqrtf(tokenVariance + epsilon);
		for(int col = 0; col < cols; col++)
		{
			int index = token * cols + col;
			float norm = (input[index] - tokenMean) * stdInverse;
			output[index] = norm * weight[col] + (hasBias ? bias[col] : 0.0f);
		}
	}	
}


void Graph_LayerNorm_Backward(ComputationGraph graph,int Y, int X, int W, int B,bool hasBias)
{
	assert(Y > - 1);assert(Y < arrlen(graph->matrix));assert(X > - 1);assert(X < arrlen(graph->matrix));assert(W > - 1);assert(W < arrlen(graph->matrix));assert(graph->matrix[W]->rows == 1);assert(graph->matrix[W]->cols == graph->matrix[X]->cols); 
	int rows  = graph->matrix[X]->rows;int cols  = graph->matrix[X]->cols;  
	float epsilon = 1e-5f;
	float *x  = graph->matrix[X]->data;
	float *dy = graph->matrix[Y]->gradients;
	float *w  = graph->matrix[W]->data;
	float *dx = graph->matrix[X]->gradients;
	float *dw = graph->matrix[W]->gradients;

	float *db = NULL;
	if(hasBias == true)
	{
		assert(B > - 1);assert(B < arrlen(graph->matrix));
		assert(graph->matrix[B]->rows == 1);assert(graph->matrix[B]->cols == cols);
		db  = graph->matrix[B]->gradients;
	}

	for(int token = 0; token < rows; token++)
	{
		float mean = 0.0f;float var  = 0.0f;float meanDxHat = 0.0f;float meanDxHatXHat = 0.0f;
		for(int c = 0; c < cols; c++){int idx = token * cols + c;mean += x[idx];}
		mean /= (float)cols;
		for(int c = 0; c < cols; c++){int idx = token * cols + c;float diff = x[idx] - mean;var += diff * diff;}
		var /= (float)cols;
		float sigma = sqrtf(var + epsilon);float invSigma = 1.0f / sigma;
		//accumulate dW/dB and compute values needed for dX
		for(int c = 0; c < cols; c++)
		{
			int idx = token * cols + c;
			float xhat  = (x[idx] - mean) * invSigma;
			float dxhat = dy[idx] * w[c];
			dw[c] += dy[idx] * xhat;
			if(hasBias){db[c] += dy[idx];}
			meanDxHat += dxhat;
			meanDxHatXHat += dxhat * xhat;
		}
		meanDxHat /= (float)cols;meanDxHatXHat  /= (float)cols;
		//dX
		for(int c = 0; c < cols; c++)
		{
			int idx = token * cols + c;
			float xhat  = (x[idx] - mean) * invSigma;
			float dxhat = dy[idx] * w[c];
			dx[idx] +=(dxhat- meanDxHat- xhat * meanDxHatXHat)* invSigma;
		}
	}
}

void Graph_ZeroGradients(ComputationGraph graph)
{
	for(size_t i = 0; i < arrlen(graph->matrix);i++){memset(graph->matrix[i]->gradients, 0, graph->matrix[i]->rows * graph->matrix[i]->cols * sizeof(float));}
}
void Graph_Backward(ComputationGraph graph, int matrixIndex, int depth)
{
	if(matrixIndex < 0 || matrixIndex > graph->globalIndex)
	{	
		//printf("here0\n");
		return;
	}
	Matrix m = graph->matrix[matrixIndex];
	for(int i = 0; i < depth; i++)
        printf("  ");
	if(m->parentIndex == NULL)
	{
		//printf("here\n");
		return;
	}
	for(size_t i = 0; i < arrlen(m->parentIndex); i++)
	{
		for(int j = 0; j < depth + 1; j++){printf("  ");}
		printf("Parent -> %d\n", m->parentIndex[i]);
		Graph_Backward(graph, m->parentIndex[i], depth + 1);
	}
}

void TestLinearLayer()
{
	uint32_t rngState = 454;
	ComputationGraph graph = CreateComputationGraph(rngState);

	int X = Graph_AppendRandomMatrix(graph, 5, 3,-10.0,10.0);
	int WT= Graph_AppendRandomMatrix(graph, 6, 3,-10.0,10.0);
	int B = Graph_AppendRandomMatrix(graph, 6, 1,-10.0,10.0);
	int Y = Graph_AppendZeroMatrix(graph, 5,6);
	Graph_SetRandomGradient(graph, Y, -10.0, 10.0);
	Graph_LinearLayer(graph, Y, X, WT, B, true);
	Graph_LinearLayer_Backward(graph, Y, X, WT, B, true);
	Graph_PrintMatrix(graph, X,true,true);
	Graph_PrintMatrix(graph, WT,true,true);
	Graph_PrintMatrix(graph, B,true,true);
	Graph_PrintMatrix(graph, Y,true,true);
	
	DestroyComputationGraph(graph);
}

void TestLayerNorm()
{
	uint32_t rngState = 4540;
	ComputationGraph graph = CreateComputationGraph(rngState);

	int X     = Graph_AppendRandomMatrix(graph, 5, 3,-10.0,10.0);
	int gamma = Graph_AppendRandomMatrix(graph, 1, 3,-10.0,10.0);
	int beta  = Graph_AppendRandomMatrix(graph, 1, 3,-10.0,10.0);
	int Y     = Graph_AppendZeroMatrix(graph,   5, 3);
	Graph_SetRandomGradient(graph, Y, -10.0, 10.0);
	Graph_LayerNorm(graph, Y, X, gamma, beta, true);
	Graph_LayerNorm_Backward(graph, Y, X, gamma, beta, true);
	Graph_PrintMatrix(graph, X,true,true);
	Graph_PrintMatrix(graph, gamma,true,true);
	Graph_PrintMatrix(graph, beta,true,true);
	Graph_PrintMatrix(graph, Y,true,true);
	
	DestroyComputationGraph(graph);
}

void TestActivations()
{
	uint32_t rngState = 4540;
	ComputationGraph graph = CreateComputationGraph(rngState);

	int X0 = Graph_AppendRandomMatrix(graph, 9, 8,-10.0,10.0);
	int WT0= Graph_AppendRandomMatrix(graph, 8, 8,-10.0,10.0);
	int B0 = Graph_AppendRandomMatrix(graph, 8, 1,-10.0,10.0);
	int Y0 = Graph_AppendZeroMatrix(graph, 9,8);int A0 = Graph_AppendZeroMatrix(graph, 9,8);
	
	int WT1= Graph_AppendRandomMatrix(graph, 7, 8,-10.0,10.0);
	int B1 = Graph_AppendRandomMatrix(graph, 7, 1,-10.0,10.0);
	int Y1 = Graph_AppendZeroMatrix(graph, 9,7);int A1 = Graph_AppendZeroMatrix(graph, 9,7);
	
	int WT2= Graph_AppendRandomMatrix(graph, 6, 7,-10.0,10.0);
	int B2 = Graph_AppendRandomMatrix(graph, 6, 1,-10.0,10.0);
	int Y2 = Graph_AppendZeroMatrix(graph, 9,6);int A2 = Graph_AppendZeroMatrix(graph, 9,6);
	
	int WT3= Graph_AppendRandomMatrix(graph, 5, 6,-10.0,10.0);
	int B3 = Graph_AppendRandomMatrix(graph, 5, 1,-10.0,10.0);
	int Y3 = Graph_AppendZeroMatrix(graph, 9,5);int A3 = Graph_AppendZeroMatrix(graph, 9, 5);
	
	int WT4= Graph_AppendRandomMatrix(graph, 4, 5,-10.0,10.0);
	int B4 = Graph_AppendRandomMatrix(graph, 4, 1,-10.0,10.0);
	int Y4 = Graph_AppendZeroMatrix(graph, 9,4);int A4 = Graph_AppendZeroMatrix(graph, 9, 4);
	
	int WT5= Graph_AppendRandomMatrix(graph, 3, 4,-10.0,10.0);
	int B5 = Graph_AppendRandomMatrix(graph, 3, 1,-10.0,10.0);
	int Y5 = Graph_AppendZeroMatrix(graph, 9,3);int A5 = Graph_AppendZeroMatrix(graph, 9, 3);
	
	Graph_SetRandomGradient(graph, A5, -10.0, 10.0);
	Graph_LinearLayer(graph, Y0, X0, WT0, B0, true); Graph_ApplyActivation(graph, A0, Y0, LEAKYRELU);
	Graph_LinearLayer(graph, Y1, A0, WT1, B1, true); Graph_ApplyActivation(graph, A1, Y1, SIGMOID);
	Graph_LinearLayer(graph, Y2, A1, WT2, B2, true); Graph_ApplyActivation(graph, A2, Y2, TANH);
	Graph_LinearLayer(graph, Y3, A2, WT3, B3, true); Graph_ApplyActivation(graph, A3, Y3, RELU);
	Graph_LinearLayer(graph, Y4, A3, WT4, B4, true); Graph_ApplyActivation(graph, A4, Y4, SILU);
	Graph_LinearLayer(graph, Y5, A4, WT5, B5, true); Graph_ApplyActivation(graph, A5, Y5, GELU);
	
	Graph_ActivationBackward(graph, A5, Y5); Graph_LinearLayer_Backward(graph, Y5, A4, WT5, B5, true);
	Graph_ActivationBackward(graph, A4, Y4); Graph_LinearLayer_Backward(graph, Y4, A3, WT4, B4, true);
	Graph_ActivationBackward(graph, A3, Y3); Graph_LinearLayer_Backward(graph, Y3, A2, WT3, B3, true);
	Graph_ActivationBackward(graph, A2, Y2); Graph_LinearLayer_Backward(graph, Y2, A1, WT2, B2, true);
	Graph_ActivationBackward(graph, A1, Y1); Graph_LinearLayer_Backward(graph, Y1, A0, WT1, B1, true);
	Graph_ActivationBackward(graph, A0, Y0); Graph_LinearLayer_Backward(graph, Y0, X0, WT0, B0, true);
	
	//Graph_PrintMatrix(graph, A5,true,true);Graph_PrintMatrix(graph, Y5,true,true);Graph_PrintMatrix(graph, WT5,true,true);Graph_PrintMatrix(graph, B5,true,true);
	//Graph_PrintMatrix(graph, A4,true,true);Graph_PrintMatrix(graph, Y4,true,true);Graph_PrintMatrix(graph, WT4,true,true);Graph_PrintMatrix(graph, B4,true,true);	
	//Graph_PrintMatrix(graph, A3,true,true);Graph_PrintMatrix(graph, Y3,true,true);Graph_PrintMatrix(graph, WT3,true,true);Graph_PrintMatrix(graph, B3,true,true);
	//Graph_PrintMatrix(graph, A2,true,true);Graph_PrintMatrix(graph, Y2,true,true);Graph_PrintMatrix(graph, WT2,true,true);Graph_PrintMatrix(graph, B2,true,true);
	//Graph_PrintMatrix(graph, A1,true,true);Graph_PrintMatrix(graph, Y1,true,true);Graph_PrintMatrix(graph, WT1,true,true);Graph_PrintMatrix(graph, B1,true,true);
	Graph_PrintMatrix(graph, A0,true,true);Graph_PrintMatrix(graph, Y0,true,true);Graph_PrintMatrix(graph, X0,true,true);Graph_PrintMatrix(graph, WT0,true,true);Graph_PrintMatrix(graph, B0,true,true);
	//printf("%3d\n",graph->matrix[A5]->parentType[0]);
	//Graph_Backward(graph, A5, 0);
	DestroyComputationGraph(graph);
}


