#include <cstdlib>
#include <iostream>
#include <stdlib.h>
#include "objects.h"
#include <csignal>
#include <ctime>
#include <time.h>
#include "run.h"
#include "brianlib/common_math.h"
#include "brianlib/cuda_utils.h"
#include "rand.h"

#include "code_objects/wang_e_group_variable_set_conditional_codeobject.h"
#include "code_objects/wang_i_group_variable_set_conditional_codeobject.h"
#include "code_objects/wang_selfnmda_synapses_create_generator_codeobject.h"
#include "code_objects/wang_nmdasum_synapses_create_array_codeobject.h"
#include "code_objects/wang_earrival_synapses_create_array_codeobject.h"
#include "code_objects/wang_nmdasum_1_synapses_create_array_codeobject.h"
#include "code_objects/wang_earrival_1_synapses_create_array_codeobject.h"
#include "code_objects/wang_iarrival_synapses_create_array_codeobject.h"
#include "code_objects/wang_external_synapses_create_generator_codeobject.h"
#include "code_objects/wang_external_1_synapses_create_generator_codeobject.h"
#include "code_objects/wang_external_2_synapses_create_generator_codeobject.h"
#include "code_objects/wang_countsyn_synapses_create_array_codeobject.h"
#include "code_objects/wang_nmdasum_1_summed_variable_nmda_post_codeobject.h"
#include "code_objects/wang_nmdasum_summed_variable_nmda_post_codeobject.h"
#include "code_objects/wang_e_stateupdater_codeobject.h"
#include "code_objects/wang_i_stateupdater_codeobject.h"
#include "code_objects/wang_e_raster_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_e_raster_spike_thresholder_codeobject.h"
#include "code_objects/wang_i_raster_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_i_raster_spike_thresholder_codeobject.h"
#include "code_objects/wang_espikes_codeobject.h"
#include "code_objects/wang_ispikes_codeobject.h"
#include "code_objects/wang_e_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_e_spike_thresholder_codeobject.h"
#include "code_objects/wang_i_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_i_spike_thresholder_codeobject.h"
#include "code_objects/wang_input_background_e_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_input_background_e_spike_thresholder_codeobject.h"
#include "code_objects/wang_input_background_i_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_input_background_i_spike_thresholder_codeobject.h"
#include "code_objects/wang_input_stimulus_e_spike_thresholder_codeobject.h"
#include "code_objects/after_run_wang_input_stimulus_e_spike_thresholder_codeobject.h"
#include "code_objects/wang_counts_run_regularly_codeobject.h"
#include "code_objects/wang_epools_run_regularly_codeobject.h"
#include "code_objects/wang_etotal_run_regularly_codeobject.h"
#include "code_objects/wang_itotal_run_regularly_codeobject.h"
#include "code_objects/wang_countsyn_pre_push_spikes.h"
#include "code_objects/before_run_wang_countsyn_pre_push_spikes.h"
#include "code_objects/wang_countsyn_pre_codeobject.h"
#include "code_objects/wang_earrival_1_pre_push_spikes.h"
#include "code_objects/before_run_wang_earrival_1_pre_push_spikes.h"
#include "code_objects/wang_earrival_1_pre_codeobject.h"
#include "code_objects/wang_earrival_pre_push_spikes.h"
#include "code_objects/before_run_wang_earrival_pre_push_spikes.h"
#include "code_objects/wang_earrival_pre_codeobject.h"
#include "code_objects/wang_external_1_pre_push_spikes.h"
#include "code_objects/before_run_wang_external_1_pre_push_spikes.h"
#include "code_objects/wang_external_1_pre_codeobject.h"
#include "code_objects/wang_external_2_pre_push_spikes.h"
#include "code_objects/before_run_wang_external_2_pre_push_spikes.h"
#include "code_objects/wang_external_2_pre_codeobject.h"
#include "code_objects/wang_external_pre_push_spikes.h"
#include "code_objects/before_run_wang_external_pre_push_spikes.h"
#include "code_objects/wang_external_pre_codeobject.h"
#include "code_objects/wang_iarrival_pre_push_spikes.h"
#include "code_objects/before_run_wang_iarrival_pre_push_spikes.h"
#include "code_objects/wang_iarrival_pre_codeobject.h"
#include "code_objects/wang_selfnmda_pre_push_spikes.h"
#include "code_objects/before_run_wang_selfnmda_pre_push_spikes.h"
#include "code_objects/wang_selfnmda_pre_codeobject.h"
#include "code_objects/wang_e_run_regularly_codeobject.h"
#include "code_objects/wang_i_run_regularly_codeobject.h"
#include "code_objects/wang_countmonitor_codeobject.h"
#include "code_objects/wang_e_spike_resetter_codeobject.h"
#include "code_objects/wang_i_spike_resetter_codeobject.h"


#include <iostream>
#include <fstream>
#include <string>
#include "cuda_profiler_api.h"




void set_from_command_line(const std::vector<std::string> args)
{
    for (const auto& arg : args) {
		// Split into two parts
		size_t equal_sign = arg.find("=");
		auto name = arg.substr(0, equal_sign);
		auto value = arg.substr(equal_sign + 1, arg.length());
		brian::set_variable_by_name(name, value);
	}
}

void _int_handler(int signal_num) {
	if (Network::_globally_running and !Network::_globally_stopped) {
		Network::_globally_stopped = true;
	} else {
		std::signal(signal_num, SIG_DFL);
		std::raise(signal_num);
	}
}

int main(int argc, char **argv)
{
    std::signal(SIGINT, _int_handler);
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() >=2 && args[0] == "--results_dir")
    {
        brian::results_dir = args[1];
        #ifdef DEBUG
        std::cout << "Setting results dir to '" << brian::results_dir << "'" << std::endl;
        #endif
        args.erase(args.begin(), args.begin()+2);
    }
        


    // seed variable set in Python through brian2.seed() calls can use this
    // variable (see device.py CUDAStandaloneDevice.generate_main_source())
    unsigned long long seed;

    //const const auto _start_time = std::chrono::high_resolution_clock::now();

    CUDA_SAFE_CALL(
            cudaSetDevice(0)
            );

    cudaDeviceProp props;
    CUDA_SAFE_CALL(
            cudaGetDeviceProperties(&props, 0)
            );
    size_t limit = 128 * 1024 * 1024;
    CUDA_SAFE_CALL(
            cudaDeviceSetLimit(cudaLimitMallocHeapSize, limit)
            );
    CUDA_SAFE_CALL(
            cudaDeviceSynchronize()
            );


    brian_start();

        


    {
        using namespace brian;

                
        for(int i=0; i<_num__array_wang_input_stimulus_e__spikespace; i++)
        {
            _array_wang_input_stimulus_e__spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_stimulus_e__spikespace[current_idx_array_wang_input_stimulus_e__spikespace],
                &_array_wang_input_stimulus_e__spikespace[0],
                sizeof(_array_wang_input_stimulus_e__spikespace[0])*_num__array_wang_input_stimulus_e__spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_input_stimulus_e__spikespace[_num__array_wang_input_stimulus_e__spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_input_stimulus_e__spikespace[current_idx_array_wang_input_stimulus_e__spikespace] + _num__array_wang_input_stimulus_e__spikespace - 1,
                                    &_array_wang_input_stimulus_e__spikespace[_num__array_wang_input_stimulus_e__spikespace - 1],
                                    sizeof(_array_wang_input_stimulus_e__spikespace[_num__array_wang_input_stimulus_e__spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_input_background_i__spikespace; i++)
        {
            _array_wang_input_background_i__spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_i__spikespace[current_idx_array_wang_input_background_i__spikespace],
                &_array_wang_input_background_i__spikespace[0],
                sizeof(_array_wang_input_background_i__spikespace[0])*_num__array_wang_input_background_i__spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_input_background_i__spikespace[_num__array_wang_input_background_i__spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_input_background_i__spikespace[current_idx_array_wang_input_background_i__spikespace] + _num__array_wang_input_background_i__spikespace - 1,
                                    &_array_wang_input_background_i__spikespace[_num__array_wang_input_background_i__spikespace - 1],
                                    sizeof(_array_wang_input_background_i__spikespace[_num__array_wang_input_background_i__spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_input_background_e__spikespace; i++)
        {
            _array_wang_input_background_e__spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_e__spikespace[current_idx_array_wang_input_background_e__spikespace],
                &_array_wang_input_background_e__spikespace[0],
                sizeof(_array_wang_input_background_e__spikespace[0])*_num__array_wang_input_background_e__spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_input_background_e__spikespace[_num__array_wang_input_background_e__spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_input_background_e__spikespace[current_idx_array_wang_input_background_e__spikespace] + _num__array_wang_input_background_e__spikespace - 1,
                                    &_array_wang_input_background_e__spikespace[_num__array_wang_input_background_e__spikespace - 1],
                                    sizeof(_array_wang_input_background_e__spikespace[_num__array_wang_input_background_e__spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_i__spikespace; i++)
        {
            _array_wang_i__spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i__spikespace[current_idx_array_wang_i__spikespace],
                &_array_wang_i__spikespace[0],
                sizeof(_array_wang_i__spikespace[0])*_num__array_wang_i__spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_i__spikespace[_num__array_wang_i__spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_i__spikespace[current_idx_array_wang_i__spikespace] + _num__array_wang_i__spikespace - 1,
                                    &_array_wang_i__spikespace[_num__array_wang_i__spikespace - 1],
                                    sizeof(_array_wang_i__spikespace[_num__array_wang_i__spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_e__spikespace; i++)
        {
            _array_wang_e__spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__spikespace[current_idx_array_wang_e__spikespace],
                &_array_wang_e__spikespace[0],
                sizeof(_array_wang_e__spikespace[0])*_num__array_wang_e__spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_e__spikespace[_num__array_wang_e__spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_e__spikespace[current_idx_array_wang_e__spikespace] + _num__array_wang_e__spikespace - 1,
                                    &_array_wang_e__spikespace[_num__array_wang_e__spikespace - 1],
                                    sizeof(_array_wang_e__spikespace[_num__array_wang_e__spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_i__raster_spikespace; i++)
        {
            _array_wang_i__raster_spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i__raster_spikespace[current_idx_array_wang_i__raster_spikespace],
                &_array_wang_i__raster_spikespace[0],
                sizeof(_array_wang_i__raster_spikespace[0])*_num__array_wang_i__raster_spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_i__raster_spikespace[_num__array_wang_i__raster_spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_i__raster_spikespace[current_idx_array_wang_i__raster_spikespace] + _num__array_wang_i__raster_spikespace - 1,
                                    &_array_wang_i__raster_spikespace[_num__array_wang_i__raster_spikespace - 1],
                                    sizeof(_array_wang_i__raster_spikespace[_num__array_wang_i__raster_spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__array_wang_e__raster_spikespace; i++)
        {
            _array_wang_e__raster_spikespace[i] = - 1;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__raster_spikespace[current_idx_array_wang_e__raster_spikespace],
                &_array_wang_e__raster_spikespace[0],
                sizeof(_array_wang_e__raster_spikespace[0])*_num__array_wang_e__raster_spikespace,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_e__raster_spikespace[_num__array_wang_e__raster_spikespace - 1] = 0;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_e__raster_spikespace[current_idx_array_wang_e__raster_spikespace] + _num__array_wang_e__raster_spikespace - 1,
                                    &_array_wang_e__raster_spikespace[_num__array_wang_e__raster_spikespace - 1],
                                    sizeof(_array_wang_e__raster_spikespace[_num__array_wang_e__raster_spikespace - 1]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        _array_defaultclock_timestep[0] = 0;
        _array_defaultclock_dt[0] = 0.0001;
        _array_defaultclock_dt[0] = 0.0001;
        _array_defaultclock_dt[0] = 0.0001;
        _array_defaultclock_dt[0] = 0.0001;
        { const unsigned long long research_runtime_seed = std::strtoull(std::getenv("WANG_NATIVE_SEED") ? std::getenv("WANG_NATIVE_SEED") : "2036112173", nullptr, 10); random_number_buffer.set_seed(research_runtime_seed); std::cout << "NATIVE_RNG_SEED " << research_runtime_seed << std::endl; }
        for(int i=0; i<_num__array_wang_e_lastspike; i++)
        {
            _array_wang_e_lastspike[i] = - 10000.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_lastspike,
                &_array_wang_e_lastspike[0],
                sizeof(_array_wang_e_lastspike[0])*_num__array_wang_e_lastspike,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_not_refractory; i++)
        {
            _array_wang_e_not_refractory[i] = true;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_not_refractory,
                &_array_wang_e_not_refractory[0],
                sizeof(_array_wang_e_not_refractory[0])*_num__array_wang_e_not_refractory,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_lastspike; i++)
        {
            _array_wang_i_lastspike[i] = - 10000.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_lastspike,
                &_array_wang_i_lastspike[0],
                sizeof(_array_wang_i_lastspike[0])*_num__array_wang_i_lastspike,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_not_refractory; i++)
        {
            _array_wang_i_not_refractory[i] = true;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_not_refractory,
                &_array_wang_i_not_refractory[0],
                sizeof(_array_wang_i_not_refractory[0])*_num__array_wang_i_not_refractory,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_tau; i++)
        {
            _array_wang_e_tau[i] = 0.02;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_tau,
                &_array_wang_e_tau[0],
                sizeof(_array_wang_e_tau[0])*_num__array_wang_e_tau,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_tau; i++)
        {
            _array_wang_i_tau[i] = 0.01;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_tau,
                &_array_wang_i_tau[0],
                sizeof(_array_wang_i_tau[0])*_num__array_wang_i_tau,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_wp; i++)
        {
            _array_wang_e_fit_wp[i] = 1.63869958082214;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_wp,
                &_array_wang_e_fit_wp[0],
                sizeof(_array_wang_e_fit_wp[0])*_num__array_wang_e_fit_wp,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_wm; i++)
        {
            _array_wang_e_fit_wm[i] = 0.8872883092666811;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_wm,
                &_array_wang_e_fit_wm[0],
                sizeof(_array_wang_e_fit_wm[0])*_num__array_wang_e_fit_wm,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_tau_nmda; i++)
        {
            _array_wang_e_fit_tau_nmda[i] = 0.115;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_nmda,
                &_array_wang_e_fit_tau_nmda[0],
                sizeof(_array_wang_e_fit_tau_nmda[0])*_num__array_wang_e_fit_tau_nmda,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_nmda_conductance; i++)
        {
            _array_wang_e_fit_nmda_conductance[i] = 1.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_nmda_conductance,
                &_array_wang_e_fit_nmda_conductance[0],
                sizeof(_array_wang_e_fit_nmda_conductance[0])*_num__array_wang_e_fit_nmda_conductance,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_fit_nmda_conductance; i++)
        {
            _array_wang_i_fit_nmda_conductance[i] = 1.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_nmda_conductance,
                &_array_wang_i_fit_nmda_conductance[0],
                sizeof(_array_wang_i_fit_nmda_conductance[0])*_num__array_wang_i_fit_nmda_conductance,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_tau_ampa; i++)
        {
            _array_wang_e_fit_tau_ampa[i] = 0.002;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_ampa,
                &_array_wang_e_fit_tau_ampa[0],
                sizeof(_array_wang_e_fit_tau_ampa[0])*_num__array_wang_e_fit_tau_ampa,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_fit_tau_ampa; i++)
        {
            _array_wang_i_fit_tau_ampa[i] = 0.002;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_tau_ampa,
                &_array_wang_i_fit_tau_ampa[0],
                sizeof(_array_wang_i_fit_tau_ampa[0])*_num__array_wang_i_fit_tau_ampa,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_tau_gaba; i++)
        {
            _array_wang_e_fit_tau_gaba[i] = 0.005;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_gaba,
                &_array_wang_e_fit_tau_gaba[0],
                sizeof(_array_wang_e_fit_tau_gaba[0])*_num__array_wang_e_fit_tau_gaba,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_fit_tau_gaba; i++)
        {
            _array_wang_i_fit_tau_gaba[i] = 0.005;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_tau_gaba,
                &_array_wang_i_fit_tau_gaba[0],
                sizeof(_array_wang_i_fit_tau_gaba[0])*_num__array_wang_i_fit_tau_gaba,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_sensory_jump; i++)
        {
            _array_wang_e_fit_sensory_jump[i] = 1.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_sensory_jump,
                &_array_wang_e_fit_sensory_jump[0],
                sizeof(_array_wang_e_fit_sensory_jump[0])*_num__array_wang_e_fit_sensory_jump,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_fit_sensory_jump; i++)
        {
            _array_wang_i_fit_sensory_jump[i] = 1.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_sensory_jump,
                &_array_wang_i_fit_sensory_jump[0],
                sizeof(_array_wang_i_fit_sensory_jump[0])*_num__array_wang_i_fit_sensory_jump,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_e_fit_inhibition; i++)
        {
            _array_wang_e_fit_inhibition[i] = 1.0407619664762169;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_inhibition,
                &_array_wang_e_fit_inhibition[0],
                sizeof(_array_wang_e_fit_inhibition[0])*_num__array_wang_e_fit_inhibition,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_i_fit_inhibition; i++)
        {
            _array_wang_i_fit_inhibition[i] = 1.0407619664762169;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_inhibition,
                &_array_wang_i_fit_inhibition[0],
                sizeof(_array_wang_i_fit_inhibition[0])*_num__array_wang_i_fit_inhibition,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_trial_idx; i++)
        {
            _array_wang_e_trial_idx[i] = _static_array__array_wang_e_trial_idx[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_trial_idx,
                &_array_wang_e_trial_idx[0],
                sizeof(_array_wang_e_trial_idx[0])*_num__array_wang_e_trial_idx,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_trial_idx; i++)
        {
            _array_wang_i_trial_idx[i] = _static_array__array_wang_i_trial_idx[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_trial_idx,
                &_array_wang_i_trial_idx[0],
                sizeof(_array_wang_i_trial_idx[0])*_num__array_wang_i_trial_idx,
                cudaMemcpyHostToDevice
            )
        );
        _array_wang_e_raster_limit[0] = 3200;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_e_raster_limit + 0,
                                    &_array_wang_e_raster_limit[0],
                                    sizeof(_array_wang_e_raster_limit[0]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        _array_wang_i_raster_limit[0] = 800;
                            CUDA_SAFE_CALL(
                                cudaMemcpy(
                                    dev_array_wang_i_raster_limit + 0,
                                    &_array_wang_i_raster_limit[0],
                                    sizeof(_array_wang_i_raster_limit[0]),
                                    cudaMemcpyHostToDevice
                                )
                            );
        for(int i=0; i<_num__static_array__array_wang_e_pool_idx; i++)
        {
            _array_wang_e_pool_idx[i] = _static_array__array_wang_e_pool_idx[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_pool_idx,
                &_array_wang_e_pool_idx[0],
                sizeof(_array_wang_e_pool_idx[0])*_num__array_wang_e_pool_idx,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_selective; i++)
        {
            _array_wang_e_selective[i] = _static_array__array_wang_e_selective[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_selective,
                &_array_wang_e_selective[0],
                sizeof(_array_wang_e_selective[0])*_num__array_wang_e_selective,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_e_group_variable_set_conditional_codeobject();
        _run_wang_i_group_variable_set_conditional_codeobject();
        _dynamic_array_wang_selfnmda_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_selfnmda_delay.resize(1));
        _dynamic_array_wang_selfnmda_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_selfnmda_delay.resize(1));
        _dynamic_array_wang_selfnmda_delay[0] = 0.0005;
        _run_wang_selfnmda_synapses_create_generator_codeobject();
        for(int i=0; i<_num__static_array__array_wang_nmdasum_sources; i++)
        {
            _array_wang_nmdasum_sources[i] = _static_array__array_wang_nmdasum_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_nmdasum_sources,
                &_array_wang_nmdasum_sources[0],
                sizeof(_array_wang_nmdasum_sources[0])*_num__array_wang_nmdasum_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_nmdasum_targets; i++)
        {
            _array_wang_nmdasum_targets[i] = _static_array__array_wang_nmdasum_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_nmdasum_targets,
                &_array_wang_nmdasum_targets[0],
                sizeof(_array_wang_nmdasum_targets[0])*_num__array_wang_nmdasum_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_nmdasum_synapses_create_array_codeobject();
        _dynamic_array_wang_earrival_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_earrival_delay.resize(1));
        _dynamic_array_wang_earrival_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_earrival_delay.resize(1));
        _dynamic_array_wang_earrival_delay[0] = 0.0005;
        for(int i=0; i<_num__static_array__array_wang_earrival_sources; i++)
        {
            _array_wang_earrival_sources[i] = _static_array__array_wang_earrival_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_earrival_sources,
                &_array_wang_earrival_sources[0],
                sizeof(_array_wang_earrival_sources[0])*_num__array_wang_earrival_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_earrival_targets; i++)
        {
            _array_wang_earrival_targets[i] = _static_array__array_wang_earrival_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_earrival_targets,
                &_array_wang_earrival_targets[0],
                sizeof(_array_wang_earrival_targets[0])*_num__array_wang_earrival_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_earrival_synapses_create_array_codeobject();
        for(int i=0; i<_num__static_array__array_wang_nmdasum_1_sources; i++)
        {
            _array_wang_nmdasum_1_sources[i] = _static_array__array_wang_nmdasum_1_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_nmdasum_1_sources,
                &_array_wang_nmdasum_1_sources[0],
                sizeof(_array_wang_nmdasum_1_sources[0])*_num__array_wang_nmdasum_1_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_nmdasum_1_targets; i++)
        {
            _array_wang_nmdasum_1_targets[i] = _static_array__array_wang_nmdasum_1_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_nmdasum_1_targets,
                &_array_wang_nmdasum_1_targets[0],
                sizeof(_array_wang_nmdasum_1_targets[0])*_num__array_wang_nmdasum_1_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_nmdasum_1_synapses_create_array_codeobject();
        _dynamic_array_wang_earrival_1_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_earrival_1_delay.resize(1));
        _dynamic_array_wang_earrival_1_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_earrival_1_delay.resize(1));
        _dynamic_array_wang_earrival_1_delay[0] = 0.0005;
        for(int i=0; i<_num__static_array__array_wang_earrival_1_sources; i++)
        {
            _array_wang_earrival_1_sources[i] = _static_array__array_wang_earrival_1_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_earrival_1_sources,
                &_array_wang_earrival_1_sources[0],
                sizeof(_array_wang_earrival_1_sources[0])*_num__array_wang_earrival_1_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_earrival_1_targets; i++)
        {
            _array_wang_earrival_1_targets[i] = _static_array__array_wang_earrival_1_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_earrival_1_targets,
                &_array_wang_earrival_1_targets[0],
                sizeof(_array_wang_earrival_1_targets[0])*_num__array_wang_earrival_1_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_earrival_1_synapses_create_array_codeobject();
        _dynamic_array_wang_iarrival_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_iarrival_delay.resize(1));
        _dynamic_array_wang_iarrival_delay.resize(1);
        THRUST_CHECK_ERROR(dev_dynamic_array_wang_iarrival_delay.resize(1));
        _dynamic_array_wang_iarrival_delay[0] = 0.0005;
        for(int i=0; i<_num__static_array__array_wang_iarrival_sources; i++)
        {
            _array_wang_iarrival_sources[i] = _static_array__array_wang_iarrival_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_iarrival_sources,
                &_array_wang_iarrival_sources[0],
                sizeof(_array_wang_iarrival_sources[0])*_num__array_wang_iarrival_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_iarrival_targets; i++)
        {
            _array_wang_iarrival_targets[i] = _static_array__array_wang_iarrival_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_iarrival_targets,
                &_array_wang_iarrival_targets[0],
                sizeof(_array_wang_iarrival_targets[0])*_num__array_wang_iarrival_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_iarrival_synapses_create_array_codeobject();
        for(int i=0; i<_num__static_array__array_wang_e__nmda_total_indices; i++)
        {
            _array_wang_e__nmda_total_indices[i] = _static_array__array_wang_e__nmda_total_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__nmda_total_indices,
                &_array_wang_e__nmda_total_indices[0],
                sizeof(_array_wang_e__nmda_total_indices[0])*_num__array_wang_e__nmda_total_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e__nmda_pool_indices; i++)
        {
            _array_wang_e__nmda_pool_indices[i] = _static_array__array_wang_e__nmda_pool_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__nmda_pool_indices,
                &_array_wang_e__nmda_pool_indices[0],
                sizeof(_array_wang_e__nmda_pool_indices[0])*_num__array_wang_e__nmda_pool_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e__arrivals_e_total_indices; i++)
        {
            _array_wang_e__arrivals_e_total_indices[i] = _static_array__array_wang_e__arrivals_e_total_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__arrivals_e_total_indices,
                &_array_wang_e__arrivals_e_total_indices[0],
                sizeof(_array_wang_e__arrivals_e_total_indices[0])*_num__array_wang_e__arrivals_e_total_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e__arrivals_e_pool_indices; i++)
        {
            _array_wang_e__arrivals_e_pool_indices[i] = _static_array__array_wang_e__arrivals_e_pool_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__arrivals_e_pool_indices,
                &_array_wang_e__arrivals_e_pool_indices[0],
                sizeof(_array_wang_e__arrivals_e_pool_indices[0])*_num__array_wang_e__arrivals_e_pool_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e__arrivals_i_indices; i++)
        {
            _array_wang_e__arrivals_i_indices[i] = _static_array__array_wang_e__arrivals_i_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e__arrivals_i_indices,
                &_array_wang_e__arrivals_i_indices[0],
                sizeof(_array_wang_e__arrivals_i_indices[0])*_num__array_wang_e__arrivals_i_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i__nmda_total_indices; i++)
        {
            _array_wang_i__nmda_total_indices[i] = _static_array__array_wang_i__nmda_total_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i__nmda_total_indices,
                &_array_wang_i__nmda_total_indices[0],
                sizeof(_array_wang_i__nmda_total_indices[0])*_num__array_wang_i__nmda_total_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i__arrivals_e_total_indices; i++)
        {
            _array_wang_i__arrivals_e_total_indices[i] = _static_array__array_wang_i__arrivals_e_total_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i__arrivals_e_total_indices,
                &_array_wang_i__arrivals_e_total_indices[0],
                sizeof(_array_wang_i__arrivals_e_total_indices[0])*_num__array_wang_i__arrivals_e_total_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i__arrivals_i_indices; i++)
        {
            _array_wang_i__arrivals_i_indices[i] = _static_array__array_wang_i__arrivals_i_indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i__arrivals_i_indices,
                &_array_wang_i__arrivals_i_indices[0],
                sizeof(_array_wang_i__arrivals_i_indices[0])*_num__array_wang_i__arrivals_i_indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_input_background_e_rates; i++)
        {
            _array_wang_input_background_e_rates[i] = _static_array__array_wang_input_background_e_rates[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_e_rates,
                &_array_wang_input_background_e_rates[0],
                sizeof(_array_wang_input_background_e_rates[0])*_num__array_wang_input_background_e_rates,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__array_wang_input_background_i_rates; i++)
        {
            _array_wang_input_background_i_rates[i] = 2400.0;
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_i_rates,
                &_array_wang_input_background_i_rates[0],
                sizeof(_array_wang_input_background_i_rates[0])*_num__array_wang_input_background_i_rates,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_external_synapses_create_generator_codeobject();
        _run_wang_external_1_synapses_create_generator_codeobject();
        _run_wang_external_2_synapses_create_generator_codeobject();
        for(int i=0; i<_num__static_array__array_wang_countsyn_sources; i++)
        {
            _array_wang_countsyn_sources[i] = _static_array__array_wang_countsyn_sources[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_countsyn_sources,
                &_array_wang_countsyn_sources[0],
                sizeof(_array_wang_countsyn_sources[0])*_num__array_wang_countsyn_sources,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_countsyn_targets; i++)
        {
            _array_wang_countsyn_targets[i] = _static_array__array_wang_countsyn_targets[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_countsyn_targets,
                &_array_wang_countsyn_targets[0],
                sizeof(_array_wang_countsyn_targets[0])*_num__array_wang_countsyn_targets,
                cudaMemcpyHostToDevice
            )
        );
        _run_wang_countsyn_synapses_create_array_codeobject();
        for(int i=0; i<_num__static_array__array_wang_countmonitor__indices; i++)
        {
            _array_wang_countmonitor__indices[i] = _static_array__array_wang_countmonitor__indices[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_countmonitor__indices,
                &_array_wang_countmonitor__indices[0],
                sizeof(_array_wang_countmonitor__indices[0])*_num__array_wang_countmonitor__indices,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_wp; i++)
        {
            _array_wang_e_fit_wp[i] = _static_array__array_wang_e_fit_wp[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_wp,
                &_array_wang_e_fit_wp[0],
                sizeof(_array_wang_e_fit_wp[0])*_num__array_wang_e_fit_wp,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_wm; i++)
        {
            _array_wang_e_fit_wm[i] = _static_array__array_wang_e_fit_wm[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_wm,
                &_array_wang_e_fit_wm[0],
                sizeof(_array_wang_e_fit_wm[0])*_num__array_wang_e_fit_wm,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_tau_nmda; i++)
        {
            _array_wang_e_fit_tau_nmda[i] = _static_array__array_wang_e_fit_tau_nmda[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_nmda,
                &_array_wang_e_fit_tau_nmda[0],
                sizeof(_array_wang_e_fit_tau_nmda[0])*_num__array_wang_e_fit_tau_nmda,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_inhibition; i++)
        {
            _array_wang_e_fit_inhibition[i] = _static_array__array_wang_e_fit_inhibition[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_inhibition,
                &_array_wang_e_fit_inhibition[0],
                sizeof(_array_wang_e_fit_inhibition[0])*_num__array_wang_e_fit_inhibition,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_fit_inhibition; i++)
        {
            _array_wang_i_fit_inhibition[i] = _static_array__array_wang_i_fit_inhibition[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_inhibition,
                &_array_wang_i_fit_inhibition[0],
                sizeof(_array_wang_i_fit_inhibition[0])*_num__array_wang_i_fit_inhibition,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_tau; i++)
        {
            _array_wang_e_tau[i] = _static_array__array_wang_e_tau[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_tau,
                &_array_wang_e_tau[0],
                sizeof(_array_wang_e_tau[0])*_num__array_wang_e_tau,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_input_background_e_rates_1; i++)
        {
            _array_wang_input_background_e_rates[i] = _static_array__array_wang_input_background_e_rates_1[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_e_rates,
                &_array_wang_input_background_e_rates[0],
                sizeof(_array_wang_input_background_e_rates[0])*_num__array_wang_input_background_e_rates,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_input_background_i_rates; i++)
        {
            _array_wang_input_background_i_rates[i] = _static_array__array_wang_input_background_i_rates[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_input_background_i_rates,
                &_array_wang_input_background_i_rates[0],
                sizeof(_array_wang_input_background_i_rates[0])*_num__array_wang_input_background_i_rates,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_nmda_conductance; i++)
        {
            _array_wang_e_fit_nmda_conductance[i] = _static_array__array_wang_e_fit_nmda_conductance[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_nmda_conductance,
                &_array_wang_e_fit_nmda_conductance[0],
                sizeof(_array_wang_e_fit_nmda_conductance[0])*_num__array_wang_e_fit_nmda_conductance,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_fit_nmda_conductance; i++)
        {
            _array_wang_i_fit_nmda_conductance[i] = _static_array__array_wang_i_fit_nmda_conductance[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_nmda_conductance,
                &_array_wang_i_fit_nmda_conductance[0],
                sizeof(_array_wang_i_fit_nmda_conductance[0])*_num__array_wang_i_fit_nmda_conductance,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_tau_ampa; i++)
        {
            _array_wang_e_fit_tau_ampa[i] = _static_array__array_wang_e_fit_tau_ampa[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_ampa,
                &_array_wang_e_fit_tau_ampa[0],
                sizeof(_array_wang_e_fit_tau_ampa[0])*_num__array_wang_e_fit_tau_ampa,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_tau_gaba; i++)
        {
            _array_wang_e_fit_tau_gaba[i] = _static_array__array_wang_e_fit_tau_gaba[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_tau_gaba,
                &_array_wang_e_fit_tau_gaba[0],
                sizeof(_array_wang_e_fit_tau_gaba[0])*_num__array_wang_e_fit_tau_gaba,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_e_fit_sensory_jump; i++)
        {
            _array_wang_e_fit_sensory_jump[i] = _static_array__array_wang_e_fit_sensory_jump[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_e_fit_sensory_jump,
                &_array_wang_e_fit_sensory_jump[0],
                sizeof(_array_wang_e_fit_sensory_jump[0])*_num__array_wang_e_fit_sensory_jump,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_fit_tau_ampa; i++)
        {
            _array_wang_i_fit_tau_ampa[i] = _static_array__array_wang_i_fit_tau_ampa[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_tau_ampa,
                &_array_wang_i_fit_tau_ampa[0],
                sizeof(_array_wang_i_fit_tau_ampa[0])*_num__array_wang_i_fit_tau_ampa,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_fit_tau_gaba; i++)
        {
            _array_wang_i_fit_tau_gaba[i] = _static_array__array_wang_i_fit_tau_gaba[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_tau_gaba,
                &_array_wang_i_fit_tau_gaba[0],
                sizeof(_array_wang_i_fit_tau_gaba[0])*_num__array_wang_i_fit_tau_gaba,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_fit_sensory_jump; i++)
        {
            _array_wang_i_fit_sensory_jump[i] = _static_array__array_wang_i_fit_sensory_jump[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_fit_sensory_jump,
                &_array_wang_i_fit_sensory_jump[0],
                sizeof(_array_wang_i_fit_sensory_jump[0])*_num__array_wang_i_fit_sensory_jump,
                cudaMemcpyHostToDevice
            )
        );
        for(int i=0; i<_num__static_array__array_wang_i_tau; i++)
        {
            _array_wang_i_tau[i] = _static_array__array_wang_i_tau[i];
        }
        CUDA_SAFE_CALL(
            cudaMemcpy(
                dev_array_wang_i_tau,
                &_array_wang_i_tau[0],
                sizeof(_array_wang_i_tau[0])*_num__array_wang_i_tau,
                cudaMemcpyHostToDevice
            )
        );
        _array_defaultclock_timestep[0] = 0;
        _array_defaultclock_t[0] = 0.0;
        _before_run_wang_countsyn_pre_push_spikes();
        _before_run_wang_earrival_1_pre_push_spikes();
        _before_run_wang_earrival_pre_push_spikes();
        _before_run_wang_external_1_pre_push_spikes();
        _before_run_wang_external_2_pre_push_spikes();
        _before_run_wang_external_pre_push_spikes();
        _before_run_wang_iarrival_pre_push_spikes();
        _before_run_wang_selfnmda_pre_push_spikes();
        dev_dynamic_array_wang_countsyn__synaptic_pre.clear();
        dev_dynamic_array_wang_countsyn__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_earrival_1__synaptic_pre.clear();
        dev_dynamic_array_wang_earrival_1__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_earrival__synaptic_pre.clear();
        dev_dynamic_array_wang_earrival__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_external_1__synaptic_pre.clear();
        dev_dynamic_array_wang_external_1__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_external_2__synaptic_pre.clear();
        dev_dynamic_array_wang_external_2__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_external__synaptic_pre.clear();
        dev_dynamic_array_wang_external__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_iarrival__synaptic_pre.clear();
        dev_dynamic_array_wang_iarrival__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_selfnmda__synaptic_pre.clear();
        dev_dynamic_array_wang_selfnmda__synaptic_pre.shrink_to_fit();
        dev_dynamic_array_wang_selfnmda_delay.clear();
        dev_dynamic_array_wang_selfnmda_delay.shrink_to_fit();
        dev_dynamic_array_wang_earrival_delay.clear();
        dev_dynamic_array_wang_earrival_delay.shrink_to_fit();
        dev_dynamic_array_wang_earrival_1_delay.clear();
        dev_dynamic_array_wang_earrival_1_delay.shrink_to_fit();
        dev_dynamic_array_wang_iarrival_delay.clear();
        dev_dynamic_array_wang_iarrival_delay.shrink_to_fit();
        dev_dynamic_array_wang_external_delay.clear();
        dev_dynamic_array_wang_external_delay.shrink_to_fit();
        dev_dynamic_array_wang_external_1_delay.clear();
        dev_dynamic_array_wang_external_1_delay.shrink_to_fit();
        dev_dynamic_array_wang_external_2_delay.clear();
        dev_dynamic_array_wang_external_2_delay.shrink_to_fit();
        dev_dynamic_array_wang_countsyn_delay.clear();
        dev_dynamic_array_wang_countsyn_delay.shrink_to_fit();
        network.clear();
        network.add(&defaultclock, _run_random_number_buffer);
        network.add(&defaultclock, _run_wang_nmdasum_1_summed_variable_nmda_post_codeobject);
        network.add(&defaultclock, _run_wang_nmdasum_summed_variable_nmda_post_codeobject);
        network.add(&defaultclock, _run_wang_e_stateupdater_codeobject);
        network.add(&defaultclock, _run_wang_i_stateupdater_codeobject);
        network.add(&defaultclock, _run_wang_e_raster_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_i_raster_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_espikes_codeobject);
        network.add(&defaultclock, _run_wang_ispikes_codeobject);
        network.add(&defaultclock, _run_wang_e_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_i_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_input_background_e_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_input_background_i_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_input_stimulus_e_spike_thresholder_codeobject);
        network.add(&defaultclock, _run_wang_counts_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_epools_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_etotal_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_itotal_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_countsyn_pre_push_spikes);
        network.add(&defaultclock, _run_wang_countsyn_pre_codeobject);
        network.add(&defaultclock, _run_wang_earrival_1_pre_push_spikes);
        network.add(&defaultclock, _run_wang_earrival_1_pre_codeobject);
        network.add(&defaultclock, _run_wang_earrival_pre_push_spikes);
        network.add(&defaultclock, _run_wang_earrival_pre_codeobject);
        network.add(&defaultclock, _run_wang_external_1_pre_push_spikes);
        network.add(&defaultclock, _run_wang_external_1_pre_codeobject);
        network.add(&defaultclock, _run_wang_external_2_pre_push_spikes);
        network.add(&defaultclock, _run_wang_external_2_pre_codeobject);
        network.add(&defaultclock, _run_wang_external_pre_push_spikes);
        network.add(&defaultclock, _run_wang_external_pre_codeobject);
        network.add(&defaultclock, _run_wang_iarrival_pre_push_spikes);
        network.add(&defaultclock, _run_wang_iarrival_pre_codeobject);
        network.add(&defaultclock, _run_wang_selfnmda_pre_push_spikes);
        network.add(&defaultclock, _run_wang_selfnmda_pre_codeobject);
        network.add(&defaultclock, _run_wang_e_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_i_run_regularly_codeobject);
        network.add(&defaultclock, _run_wang_countmonitor_codeobject);
        network.add(&defaultclock, _run_wang_e_spike_resetter_codeobject);
        network.add(&defaultclock, _run_wang_i_spike_resetter_codeobject);
        set_from_command_line(args);
        network.run(3.0, NULL, 10.0);
        random_number_buffer.run_finished();
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        CUDA_SAFE_CALL(cudaProfilerStop());
        _after_run_wang_e_raster_spike_thresholder_codeobject();
        _after_run_wang_i_raster_spike_thresholder_codeobject();
        _after_run_wang_e_spike_thresholder_codeobject();
        _after_run_wang_i_spike_thresholder_codeobject();
        _after_run_wang_input_background_e_spike_thresholder_codeobject();
        _after_run_wang_input_background_i_spike_thresholder_codeobject();
        _after_run_wang_input_stimulus_e_spike_thresholder_codeobject();
        _debugmsg_wang_espikes_codeobject();
        
        _debugmsg_wang_ispikes_codeobject();
        
        _debugmsg_wang_countsyn_pre_codeobject();
        
        _debugmsg_wang_earrival_1_pre_codeobject();
        
        _debugmsg_wang_earrival_pre_codeobject();
        
        _debugmsg_wang_external_1_pre_codeobject();
        
        _debugmsg_wang_external_2_pre_codeobject();
        
        _debugmsg_wang_external_pre_codeobject();
        
        _debugmsg_wang_iarrival_pre_codeobject();
        
        _debugmsg_wang_selfnmda_pre_codeobject();

    }


        

    brian_end();
        


    return 0;
}