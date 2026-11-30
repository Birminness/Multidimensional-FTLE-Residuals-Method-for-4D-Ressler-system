#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <stdio.h>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;
using Tensor = std::vector<Mat>;

// Параметры системы Лоренца
double a = 0.25;
double b = -35;
double c = 0.4;
double dc = 0.05;

// Правая часть системы уравнений: dx/dt = f(x)
Vec f(const Vec& x) {
    return {
        -x[1] - x[2],
        x[0] + a*x[1] + x[3],
        b + x[0] * x[2],
        -c*x[2] + dc * x[3] 
    };
}

// Аналитическая матрица Якоби J(x) = df/dx
Mat jacobian(const Vec& x) {
    return {
        {0.0, -1.0, -1.0,  0.0},
        {1.0,  a,   0.0, 1.0},
        {x[2], 0.0, x[0], 0.0},
		{0.0, 0.0, -c, dc} 
    };
}

// Умножение матрицы Якоби на векторы возмущений: dV/dt = J(x) * V
// V хранится по столбцам: V[k] - это k-й вектор возмущения
Mat variations(const Vec& x, const Mat& V) {
    size_t n = x.size();
    Mat J = jacobian(x);
    Mat dV(n, Vec(n, 0.0));

    for (size_t k = 0; k < n; ++k) {         // по векторам возмущений
        for (size_t i = 0; i < n; ++i) {     // по строкам якобиана
            for (size_t j = 0; j < n; ++j) { // по столбцам якобиана
                dV[k][i] += J[i][j] * V[k][j];
            }
        }
    }
    return dV;
}

// Один шаг метода Рунге-Кутты 4-го порядка для основной системы (без вариаций)
Vec rk4_step_state(const Vec& x, double dt) {
    size_t n = x.size();
    Vec k1 = f(x);
    Vec x2(n), x3(n), x4(n);

    for (size_t i = 0; i < n; ++i) x2[i] = x[i] + 0.5 * dt * k1[i];
    Vec k2 = f(x2);

    for (size_t i = 0; i < n; ++i) x3[i] = x[i] + 0.5 * dt * k2[i];
    Vec k3 = f(x3);

    for (size_t i = 0; i < n; ++i) x4[i] = x[i] + dt * k3[i];
    Vec k4 = f(x4);

    Vec x_next(n);
    for (size_t i = 0; i < n; ++i) {
        x_next[i] = x[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    
    return x_next;
}

// Совместный шаг RK4 для траектории x и базиса возмущений V
void rk4_step_joint(Vec& x, Mat& V, double dt) {
    size_t n = x.size();

    Vec kx1 = f(x);
    Mat kv1 = variations(x, V);

    Vec x2(n);
    Mat V2(n, Vec(n));
    for (size_t i = 0; i < n; ++i) {
        x2[i] = x[i] + 0.5 * dt * kx1[i];
        for (size_t k = 0; k < n; ++k) V2[k][i] = V[k][i] + 0.5 * dt * kv1[k][i];
    }
    Vec kx2 = f(x2);
    Mat kv2 = variations(x2, V2);

    Vec x3(n);
    Mat V3(n, Vec(n));
    for (size_t i = 0; i < n; ++i) {
        x3[i] = x[i] + 0.5 * dt * kx2[i];
        for (size_t k = 0; k < n; ++k) V3[k][i] = V[k][i] + 0.5 * dt * kv2[k][i];
    }
    Vec kx3 = f(x3);
    Mat kv3 = variations(x3, V3);

    Vec x4(n);
    Mat V4(n, Vec(n));
    for (size_t i = 0; i < n; ++i) {
        x4[i] = x[i] + dt * kx3[i];
        for (size_t k = 0; k < n; ++k) V4[k][i] = V[k][i] + dt * kv3[k][i];
    }
    Vec kx4 = f(x4);
    Mat kv4 = variations(x4, V4);

    // Обновление состояния и векторов
    for (size_t i = 0; i < n; ++i) {
        x[i] += (dt / 6.0) * (kx1[i] + 2.0 * kx2[i] + 2.0 * kx3[i] + kx4[i]);
        for (size_t k = 0; k < n; ++k) {
            V[k][i] += (dt / 6.0) * (kv1[k][i] + 2.0 * kv2[k][i] + 2.0 * kv3[k][i] + kv4[k][i]);
        }
    }
}

// Модифицированная ортогонализация Грама-Шмидта (MGS)
// Возвращает массив норм d_k для накопления логарифмов
Vec gram_schmidt(Mat& V) {
    size_t n = V.size();
    Vec norms(n, 0.0);

    for (size_t k = 0; k < n; ++k) {
        // Вычитаем проекции на предыдущие ортонормированные векторы
        for (size_t j = 0; j < k; ++j) {
            double dot = 0.0;
            for (size_t i = 0; i < n; ++i) {
                dot += V[k][i] * V[j][i];
            }
            for (size_t i = 0; i < n; ++i) {
                V[k][i] -= dot * V[j][i];
            }
        }

        // Вычисляем норму (длину) вектора
        double norm = 0.0;
        for (size_t i = 0; i < n; ++i) {
            norm += V[k][i] * V[k][i];
        }
        norm = std::sqrt(norm);
        norms[k] = norm;
		
        // Нормируем вектор
        for (size_t i = 0; i < n; ++i) {
            V[k][i] /= norm;
        }
    }
    return norms;
}

int main() {
	
	const size_t n = 4;
	const int mn = 1000;                // Размерность системы
    double dt = 0.00002;
    const int trans_steps = 0*5000;      // Шаги на выход на аттрактор (T = 50)
    const int steps_per_norm = 10;     // Шагов между ортогонализациями (tau = 0.1)
    const int total_cycles = 50000;    // Число циклов перенормировки (T = 5000)
	FILE* out;
	out = fopen("Ressler vibe//output.txt", "w");
	
	
	
	for(int ij = 0; ij < 25; ij++)
	{
	
    // 1. Начальное состояние и выход на аттрактор
    Vec x = {-20.0, 0.0, 0.0, 15.0};
    for (int i = 0; i < trans_steps; ++i) {
        x = rk4_step_state(x, dt);
    }

    // 2. Инициализация ортонормированного базиса возмущений (единичная матрица)
    Mat V(n, Vec(n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        V[i][i] = 1.0;
    }

    Vec sum_log(n, 0.0);
    Vec sum_log50(50, 0.0);
    Vec sum_log50_prev(50, 0.0);
    double sum_dif[50] = {0.0};
    double sum_dif_common = 0.0;
    double prev_log[50][49] = {0.0};
    double sum_logs[50][50] = {0.0};
    double total_sum[20] = {0.0};
    double total_average = 0.0;
	int total_windows[20] = {0};
	int sumt = 0;
	int kmax = 0;
	int kindex = 0;
	int kindexmax = 0;
	int iimax = 0;
	int iimin = 60;
	int iidif_max = 0;
	int iiindexmax = -1;
	int ii_was[50] = {-1};
	long imin = 5 * total_cycles;
	long imax = 0;
	long scaling = 10;
	

    // 3. Основной цикл алгоритма Бенеттина
    for (long i = 0; i < 2 * total_cycles / 50; ++i) {
        // Интегрируем на интервале tau = steps_per_norm * dt
        for (int s = 0; s < steps_per_norm; ++s) {
            rk4_step_joint(x, V, dt);
        }

        // Ортогонализируем и получаем коэффициенты растяжения
        Vec d = gram_schmidt(V);

        // Накапливаем логарифмы
        for (size_t k = 0; k < n; ++k) {
            sum_log[k] += std::log(d[k]);
        }
	 
    for(int nume = 0; nume < 20; nume++) {
	
    for(int ii = 1; ii < 50; ++ii) {
    	
    	//sum_log50[ii-1] = std::log(d[0]) - prev_log[49][ii-1]; // сначала накапливаем текущий шаг
    	
		for (int k = 0; k < 50; k++)	
			if((i % (scaling * ii + scaling * ii * k / 50) == 0) && ((i / (scaling * ii + scaling * ii * k / 50)) < 2) && (i > 0)) {
				
				if((k + 1) % 5 == 0) 
					{	

						sum_log50[kindex] = sum_log50[kindex] / 5.0;
						sum_logs[ii-1][kindex] = sum_log50[kindex];
						kindex = kindex + 1;
					}
				else {
				 sum_log50[kindex] += ((sum_log[0] - prev_log[49-k][ii-1])/ (ii * 1000 * steps_per_norm * dt)); }
        	}
	
		if(kindex > 0) {
				kindexmax = std::max(kindexmax, kindex);
				iimax = ii;
				iimin = std::min(ii, iimin);
				iidif_max = std::max(iidif_max, iimax - iimin);
				iiindexmax++;
				ii_was[iiindexmax] = ii;
		}
		
		if(kindex > 0)
			for(int jj = 0; jj < kindex; jj++) {
				sum_log50_prev[jj] = sum_log50[jj];
				sum_log50[jj] = 0.0;
			}
		kindex = 0;
	
	
		if(i % (ii * 1000 / 50) == 0)
    		for(int hh = 49; hh >= 0; hh--)
				if (hh == 0) prev_log[hh][ii-1] = sum_log[0];
				else prev_log[hh][ii-1] = prev_log[hh-1][ii-1];
					
		}

	 	if((kindexmax > 0) && (iimax > iimin))
	 		total_windows[nume] += iiindexmax + 1; 
	 	
		bool mat_sme[50][50] = {false};
		
		if((iimin < 60) && (iimax > iimin))
		for(int jj = 0; jj <= iiindexmax; jj++) 
			for(int kk = 0; kk <= iiindexmax; kk++)
				{
					for(int jk = 0; jk < kindexmax; jk++)
						if(!mat_sme[ii_was[jj]-1][ii_was[kk]-1] & !mat_sme[ii_was[kk]-1][ii_was[jj]-1]) sum_dif[ii_was[jj]-1] += std::abs(sum_logs[ii_was[jj]-1][jk] - sum_logs[ii_was[kk]-1][jk]);
						
					mat_sme[ii_was[jj]-1][ii_was[kk]-1] = true;
					mat_sme[ii_was[kk]-1][ii_was[jj]-1] = true;				
				}
				
		for(int jj = 0; jj < 50; jj++) 
			for(int kk = 0; jj < 50; jj++)
					mat_sme[jj][kk] = false;		
		
		for(int jj = 0; jj <= iiindexmax; jj++)
			sum_dif_common += sum_dif[ii_was[jj]-1];	
		
		if((kindexmax > 0) && (iimax > iimin)) {
			total_sum[nume] += sum_dif_common/ ((double) (kindexmax));
		}
		
		//if((kindexmax > 0) && (iimax > iimin))	
		//	out << i << " " << sum_dif_common / (49.0*49.0) << " " << iimax - iimin << "\n";
		sum_dif_common = 0;
		
		
		for(int jj = 0; jj < 50; jj++){
			sum_dif[jj] = 0;
			ii_was[jj] = -1;
		}
		
		iiindexmax = -1;
		kindexmax = 0;
		iimax = 0;
		iimin = 60;
		
		if(scaling < 100) scaling += 10;
			else scaling += 100;
			
			
		}
			
			scaling = 10;
		}
	/*
	for(int i = 0; i < 19; i++)
	{
		total_sum[i] = 2.5 * total_sum[i] / (sum_log[0] * total_windows[i]);
		
		if(i < 10) {
			out << scaling + i * scaling << " " << total_sum[i] << "\n";
			if(i == 9) scaling = scaling * 10;
		}
		else
			out << scaling + (i - 9) * scaling << " " << total_sum[i] << "\n";
	}
	*/
	//==========================================================
	/*double sigma_min = 1.0;
	double sigma = 0.0;
	double ui[10] = {0.0}, vi[10] = {0.0};
	double ui_med = 0.0, vi_med = 0.0;
	double alpha_best = 0.0;
	double quality = 0;
	double quality_max = 0;
	double alpha = 0;
	double cross_dif = 0, pow_dif = 0;
	double b_sv = 0;
	double Slast = 0;
	int k_best = 0, j_best = 0;
	scaling = 100.0;
	
	for(int j = 5; j < 20; j++) {
	
		for(int k = 9; k < 20 - j; k++) {
		
		alpha = cross_dif = pow_dif = 0.0;
	if(k + j - 1 < 20) {

	scaling = 100;
	for(int i = k; i < k + j; i++)
		{
			ui[i - k] = std::log(scaling * (i - k + 1));
			vi[i - k] = std::log(total_sum[i]);
			ui_med += ui[i - k]/j;
			vi_med += vi[i - k]/j;
		}
	
	cross_dif = pow_dif = 0.0;
	for(int i = 0; i < j; i++)
		{
			cross_dif += (ui[i] - ui_med) * (vi[i] - vi_med);
			pow_dif += (ui[i] - ui_med) * (ui[i] - ui_med);
		}
	alpha = -cross_dif/pow_dif;
	b_sv = vi_med + alpha*ui_med;
	Slast = 0.0;
	for(int i = k; i < k + j; i++)
		Slast += (vi[i - k] - (-alpha * ui[i - k] + b_sv)) * (vi[i - k] - (-alpha * ui[i - k] + b_sv));
	Slast = Slast/(j - 2);
	sigma = std::sqrt(Slast / pow_dif);
	
	quality = std::log(((double) k + (double)j) / (double)k) * alpha / sigma;
	if(quality > quality_max) {
		alpha_best = alpha;
		k_best = k;
		j_best = j;
		sigma_min = sigma;
	}
	quality_max = std::max(quality, quality_max);
	}
	
		ui_med = 0;
		vi_med = 0;	
	
	}

}*/
	//==============================================
	
	//======average======
		for(int i = 0; i < 20; i++)
				total_average += total_sum[i] / 20.0;
			
		fprintf(out, "%f %f\n", b, total_average);	
		std::cout << b << " total_average = " << total_average << "\n";
		std::cout << "\n";
		b += 100.0 / 25.0;
}
	//======average======
	
//	std::cout << "dif_max_ii " << iidif_max << " alpha " << alpha_best << " sigma " << sigma_min << " j_best " << j_best << " k_best " << k_best << "\n";
	//std::cout << "imin " << imin << " imax " << imax << "\n"; 
    // 4. Вычисление и вывод результатов
    double total_time = total_cycles * steps_per_norm * dt;
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "Спектр показателей Ляпунова:\n";
    
    double sum_le = 0.0;
    /*for (size_t k = 0; k < n; ++k) {
        double le = 0.5 * sum_log[k] / total_time;
        sum_le += le;
        std::cout << "lambda_" << (k + 1) << " = " << le << "\n";
    }
    std::cout << "the sum of degrees " << sum_le 
              << "\n";
	*/
	fclose(out);

    return 0;
}