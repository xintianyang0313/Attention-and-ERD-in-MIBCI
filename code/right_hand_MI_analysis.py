import mne
import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch
import warnings
from sklearn.cluster import DBSCAN

warnings.filterwarnings('ignore')

# 文件路径（三个run）
edf_files = [
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R04.edf",
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R08.edf",
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R12.edf"
]
csv_files = [
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R04_events.csv",
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R08_events.csv",
    r"/Users/yangxintian/Desktop/Physionet passage 1 data/S050/S050R12_events.csv"
]


#工具函数
def apply_high_pass(data, sfreq, cutoff=0.5):
    nyquist = sfreq / 2.0
    high = cutoff / nyquist
    b, a = butter(4, high, btype='high')
    return filtfilt(b, a, data)


def apply_band_pass(data, sfreq, lowcut, highcut):
    nyquist = sfreq / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(4, [low, high], btype='band')
    return filtfilt(b, a, data)


def apply_laplacian(data, channel_name, all_data, all_channels, neighbor_dict):
    if channel_name not in neighbor_dict:
        return data
    neighbors = neighbor_dict[channel_name]
    neighbor_indices = []
    for neighbor in neighbors:
        if neighbor in all_channels:
            try:
                idx = all_channels.index(neighbor)
                neighbor_indices.append(idx)
            except:
                continue
    if neighbor_indices:
        neighbor_avg = np.mean(all_data[neighbor_indices], axis=0)
        return data - neighbor_avg
    return data


def extract_optimized_epoch(data, onset_sample, duration_samples, sfreq):
    "去掉前后各0.5秒"
    trim_samples = int(0.5 * sfreq)
    start_sample = onset_sample + trim_samples
    end_sample = onset_sample + duration_samples - trim_samples
    if end_sample > start_sample and (end_sample - start_sample) >= int(1.0 * sfreq):
        return data[start_sample:end_sample], start_sample, end_sample
    else:
        return data[onset_sample:onset_sample + duration_samples], onset_sample, onset_sample + duration_samples


# 邻居定义
engagement_neighbors = {
    'F7..': ['F5..', 'Af7.', 'Ft7.', 'Fc5.'],
    'Af7.': ['Fp1.', 'Af3.', 'F7..', 'F5..'],
    'Fp1.': ['Af7.', 'Af3.', 'Fpz.', 'Afz.'],
    'Fpz.': ['Fp1.', 'Fp2.', 'Fpz.', 'Af4.'],
    'Fp2.': ['Fpz.', 'Af4.', 'Af8.', 'Afz.'],
    'Af8.': ['F8..', 'Af4.', 'Fp2.', 'F6..'],
    'F8..': ['Fc6.', 'Af8.', 'Ft8.', 'F6..'],
    'T8..': ['C6..', 'Ft8.', 'Tp8.', 'Fc6.'],
    'P8..': ['P6..', 'Tp8.', 'Po8.', 'Cp6.'],
    'Po8.': ['O2..', 'Po4.', 'O2..', 'P6..'],
    'O2..': ['Oz..', 'Po8.', 'Po4.', 'Poz.'],
    'Oz..': ['Poz.', 'O1..', 'O2..', 'Po4.'],
    'O1..': ['Oz..', 'Po7.', 'Po3.', 'Poz.'],
    'Po7.': ['P7..', 'Po3.', 'O1..', 'P5..'],
    'P7..': ['P5..', 'Tp7.', 'Po7.'],
    'T7..': ['Ft7.', 'C5..', 'Tp7.', 'Cp5.'],
    'F3..': ['Af3.', 'F1..', 'F5..', 'Fc3.'],
    'Fz..': ['Afz.', 'F2..', 'F1..', 'Fcz.'],
    'F4..': ['Af4.', 'F6..', 'F2..', 'Fc4.'],
    'Fc5.': ['F5..', 'Ft7.', 'C5..', 'Fc3.'],
    'Fc6.': ['F6..', 'Fc4.', 'C6..', 'Ft8.'],
    'C3..': ['Fc3.', 'C1..', 'C5..', 'Cp3.'],
    'Cz..': ['Fcz.', 'C2..', 'C1..', 'Cpz.'],
    'C4..': ['Fc4.', 'C6..', 'C2..', 'Cp2.'],
    'Cp5.': ['C5..', 'Tp7.', 'P5..', 'Cp3.'],
    'Cp6.': ['Cp4.', 'Tp8.', 'P6..', 'Cp4.'],
    'P3..': ['Cp3.', 'P1..', 'Po3.', 'P5..'],
    'Pz..': ['Cpz.', 'P2..', 'Poz.', 'P1..'],
    'P4..': ['Cp4.', 'P6..', 'Po4.', 'P2..']
}

attention_neighbors = {
    'Fpz.': ['Fp1.', 'Fp2.', 'Fpz.', 'Af4.'],
    'Fp1.': ['Af7.', 'Af3.', 'Fpz.', 'Afz.'],
    'Fp2.': ['Fpz.', 'Af4.', 'Af8.', 'Afz.'],
    'F7..': ['F5..', 'Af7.', 'Ft7.', 'Fc5.'],
    'F8..': ['Fc6.', 'Af8.', 'Ft8.', 'F6..'],
    'F3..': ['Af3.', 'F1..', 'F5..', 'Fc3.'],
    'F4..': ['Af4.', 'F6..', 'F2..', 'Fc4.'],
    'Fz..': ['Afz.', 'F2..', 'F1..', 'Fcz.'],
    'Af7.': ['Fp1.', 'Af3.', 'F7..', 'F5..'],
    'Af8.': ['F8..', 'Af4.', 'Fp2.']
}

engagement_channels = ['F7..', 'Af7.', 'Fp1.', 'Fpz.', 'Fp2.', 'Af8.', 'F8..', 'T8..', 'P8..', 'Po8.',
                       'O2..', 'Oz..', 'O1..', 'Po7.', 'P7..', 'T7..', 'F3..', 'Fz..', 'F4..', 'Fc5.',
                       'Fc6.', 'C3..', 'Cz..', 'C4..', 'Cp5.', 'Cp6.', 'P3..', 'Pz..', 'P4..']

attention_channels = ['F4..', 'F3..', 'Fz..']


# 获取所有T2 trial的ERD值（针对C3）
def get_all_erd_values_c3(edf_files, csv_files):
    "收集所有run中所有T2 trial的ERD值（C3通道，右手运动）"
    all_erd_values = []
    trial_info = []  # 存储每个trial的详细信息
    all_envelopes_t0 = []  # 存储所有T0 trial的包络
    all_envelopes_t1 = []  # 存储所有T1 trial的包络（T0后的T1作为基线）
    all_envelopes_t2 = []  # 存储所有T2 trial的包络

    for run_idx, (edf_path, csv_path) in enumerate(zip(edf_files, csv_files), 1):
        print(f"处理 Run {run_idx}: {edf_path.split('/')[-1]}")

        # 加载数据
        raw = mne.io.read_raw_edf(edf_path, preload=True)
        sfreq = raw.info['sfreq']

        # 加载事件
        df = pd.read_csv(csv_path)
        current_onset = 0.0
        onsets = []
        for i in range(len(df)):
            onsets.append(current_onset)
            current_onset += df.loc[i, 'Duration']
        df['Onset'] = onsets

        # 找到所有T2事件（C3对应右手运动）
        t2_indices = df[df['Event'] == 'T2'].index.tolist()
        print(f"  找到 {len(t2_indices)} 个T2事件")

        for t2_idx in t2_indices:
            # 找前一个T1和T0（T0 → T1 → T2结构）
            t1_idx = None
            t0_idx = None

            # 先找T1
            for i in range(t2_idx - 1, -1, -1):
                if df.iloc[i]['Event'] == 'T1':
                    t1_idx = i
                    break

            if t1_idx is None:
                continue

            # 再找T0
            for i in range(t1_idx - 1, -1, -1):
                if df.iloc[i]['Event'] == 'T0':
                    t0_idx = i
                    break

            if t0_idx is None:
                continue

            t0_row = df.iloc[t0_idx]
            t1_row = df.iloc[t1_idx]
            t2_row = df.iloc[t2_idx]

            # 转换为样本点
            t0_onset_sample = int(t0_row['Onset'] * sfreq)
            t0_duration_samples = int(t0_row['Duration'] * sfreq)
            t1_onset_sample = int(t1_row['Onset'] * sfreq)
            t1_duration_samples = int(t1_row['Duration'] * sfreq)
            t2_onset_sample = int(t2_row['Onset'] * sfreq)
            t2_duration_samples = int(t2_row['Duration'] * sfreq)

            # 提取C3通道数据
            t0_raw_full = raw.get_data(picks='C3..', start=t0_onset_sample,
                                       stop=t0_onset_sample + t0_duration_samples)[0]
            t1_raw_full = raw.get_data(picks='C3..', start=t1_onset_sample,
                                       stop=t1_onset_sample + t1_duration_samples)[0]
            t2_raw_full = raw.get_data(picks='C3..', start=t2_onset_sample,
                                       stop=t2_onset_sample + t2_duration_samples)[0]

            t0_raw, t0_start_opt, t0_end_opt = extract_optimized_epoch(t0_raw_full, 0, t0_duration_samples, sfreq)
            t1_raw, t1_start_opt, t1_end_opt = extract_optimized_epoch(t1_raw_full, 0, t1_duration_samples, sfreq)
            t2_raw, t2_start_opt, t2_end_opt = extract_optimized_epoch(t2_raw_full, 0, t2_duration_samples, sfreq)

            # 单位检查
            if np.max(np.abs(t0_raw)) < 0.001:
                t0_raw = t0_raw * 1000000
                t1_raw = t1_raw * 1000000
                t2_raw = t2_raw * 1000000

            # 1. High-pass filtering (>0.5 Hz)
            t0_hp = apply_high_pass(t0_raw, sfreq, 0.5)
            t1_hp = apply_high_pass(t1_raw, sfreq, 0.5)
            t2_hp = apply_high_pass(t2_raw, sfreq, 0.5)

            # 2. Laplacian filtering
            if 'C3..' in engagement_neighbors:
                t0_all = raw.get_data(start=t0_onset_sample + t0_start_opt,
                                      stop=t0_onset_sample + t0_end_opt)
                t1_all = raw.get_data(start=t1_onset_sample + t1_start_opt,
                                      stop=t1_onset_sample + t1_end_opt)
                t2_all = raw.get_data(start=t2_onset_sample + t2_start_opt,
                                      stop=t2_onset_sample + t2_end_opt)

                t0_hp = apply_laplacian(t0_hp, 'C3..', t0_all, raw.ch_names, engagement_neighbors)
                t1_hp = apply_laplacian(t1_hp, 'C3..', t1_all, raw.ch_names, engagement_neighbors)
                t2_hp = apply_laplacian(t2_hp, 'C3..', t2_all, raw.ch_names, engagement_neighbors)

            # 3. Band-pass filtering (8-14 Hz)
            t0_bp = apply_band_pass(t0_hp, sfreq, 8, 14)
            t1_bp = apply_band_pass(t1_hp, sfreq, 8, 14)
            t2_bp = apply_band_pass(t2_hp, sfreq, 8, 14)

            # 4. Hilbert transform
            t0_hilbert = hilbert(t0_bp)
            t1_hilbert = hilbert(t1_bp)
            t2_hilbert = hilbert(t2_bp)

            # 5. Absolute magnitude
            t0_envelope = np.abs(t0_hilbert)
            t1_envelope = np.abs(t1_hilbert)
            t2_envelope = np.abs(t2_hilbert)

            # 存储包络数据用于后续平均
            all_envelopes_t0.append(t0_envelope)
            all_envelopes_t1.append(t1_envelope)
            all_envelopes_t2.append(t2_envelope)

            # 存储trial信息（暂时不计算ERD）
            trial_info.append({
                'run': run_idx,
                'trial_num': len(trial_info) + 1,
                't0_time': t0_row['Onset'],
                't1_time': t1_row['Onset'],
                't2_time': t2_row['Onset'],
                't0_duration': t0_row['Duration'],
                't1_duration': t1_row['Duration'],
                't2_duration': t2_row['Duration'],
                't0_envelope': t0_envelope,
                't1_envelope': t1_envelope,
                't2_envelope': t2_envelope,
                'ERD_raw': None,  # 稍后计算
                'is_outlier': False
            })

    # 6. 在所有trial上平均包络
    if all_envelopes_t0 and all_envelopes_t2:
        # 确保所有envelope长度相同（取最短的长度）
        min_len = min(
            min(len(e) for e in all_envelopes_t0),
            min(len(e) for e in all_envelopes_t2)
        )

        # 截断到相同长度并平均
        avg_envelope_t0 = np.mean([e[:min_len] for e in all_envelopes_t0], axis=0)
        avg_envelope_t2 = np.mean([e[:min_len] for e in all_envelopes_t2], axis=0)

        # 7. 基线校正：使用描述中的公式 ERD% = (A-R)/R × 100
        # 这里A和R是包络平方的平均（功率）
        R_power = np.mean(avg_envelope_t0 ** 2)
        A_power = np.mean(avg_envelope_t2 ** 2)

        if R_power > 0:
            overall_erd = ((A_power - R_power) / R_power) * 100

            # 计算每个trial的ERD（可选，用于统计分析）
            for i, info in enumerate(trial_info):
                if i < len(all_envelopes_t0):
                    t0_env = all_envelopes_t0[i][:min_len]
                    t2_env = all_envelopes_t2[i][:min_len]
                    R_i = np.mean(t0_env ** 2)
                    A_i = np.mean(t2_env ** 2)
                    if R_i > 0:
                        erd_i = ((A_i - R_i) / R_i) * 100
                        info['ERD_raw'] = erd_i
                        all_erd_values.append(erd_i)

        print(f"总体ERD计算: R_power={R_power:.6f}, A_power={A_power:.6f}, ERD={overall_erd:.2f}%")

    return np.array(all_erd_values), trial_info


#  使用DBSCAN进行剔除bad trial
def detect_and_remove_outliers_statistical(all_erd_values, trial_info):
    """使用DBSCAN聚类检测异常值"""

    if len(all_erd_values) < 10:
        print("数据点太少，无法使用DBSCAN")
        return all_erd_values, trial_info, []

    print(f"\n{'=' * 80}")
    print("DBSCAN聚类异常值检测")
    print(f"{'=' * 80}")

    # 将ERD值转换为2D数组（DBSCAN需要）
    X = all_erd_values.reshape(-1, 1)

    # 使用DBSCAN（eps越小越严格，min_samples越大越严格）
    dbscan = DBSCAN(eps=5.0, min_samples=3)  # eps=5表示ERD相差5%以内的视为同一类
    labels = dbscan.fit_predict(X)

    # 标记异常值（label=-1表示异常值）
    outliers = []
    for i, label in enumerate(labels):
        if label == -1:
            trial_info[i]['is_outlier'] = True
            outliers.append(i)

    # 输出信息
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"检测到 {n_clusters} 个簇")
    print(f"异常值数量: {len(outliers)}/{len(all_erd_values)}")

    # 过滤
    cleaned = [erd for i, erd in enumerate(all_erd_values) if i not in outliers]
    cleaned_info = [info for i, info in enumerate(trial_info) if i not in outliers]

    return np.array(cleaned), cleaned_info, outliers


#  计算清洗后的ERD平均值
def calculate_cleaned_erd_averages(cleaned_trial_info, edf_files):
    """计算清洗后每个run的平均ERD和总平均"""

    # 按run分组
    run_stats = {}
    for run_idx in range(1, len(edf_files) + 1):
        run_trials = [t for t in cleaned_trial_info if t['run'] == run_idx]
        if run_trials:
            run_erd_values = [t['ERD_raw'] for t in run_trials]
            run_stats[run_idx] = {
                'n_trials': len(run_trials),
                'mean_erd': np.mean(run_erd_values),
                'std_erd': np.std(run_erd_values),
                'min_erd': min(run_erd_values),
                'max_erd': max(run_erd_values)
            }

    return run_stats


# 按照新指令计算的认知指数（修改为T2）
def calculate_cognitive_index_new_pipeline_T2(
        edf_path,
        csv_path,
        channel_list,
        neighbors_dict,
        index_type='engagement'
):
    "按照新指令计算认知指数（针对T2事件，右手运动）"

    raw = mne.io.read_raw_edf(edf_path, preload=True)
    sfreq = raw.info['sfreq']

    df = pd.read_csv(csv_path)

    # 计算onset
    current_onset = 0.0
    onsets = []
    for i in range(len(df)):
        onsets.append(current_onset)
        current_onset += df.loc[i, 'Duration']
    df['Onset'] = onsets

    # 找到所有T2（右手运动）
    t2_indices = df[df['Event'] == 'T2'].index.tolist()

    # 存储每个trial的log指数值
    trial_log_indices = []

    for t2_idx in t2_indices:
        # 找最近的T1和T0（T0 → T1 → T2结构）
        t1_idx = None
        t0_idx = None

        # 先找T1
        for i in range(t2_idx - 1, -1, -1):
            if df.iloc[i]['Event'] == 'T1':
                t1_idx = i
                break

        if t1_idx is None:
            continue

        # 再找T0（只用于时间参考）
        for i in range(t1_idx - 1, -1, -1):
            if df.iloc[i]['Event'] == 'T0':
                t0_idx = i
                break

        if t0_idx is None:
            continue

        t0_row = df.iloc[t0_idx]
        t1_row = df.iloc[t1_idx]
        t2_row = df.iloc[t2_idx]

        t0_onset = int(t0_row['Onset'] * sfreq)
        t0_len = int(t0_row['Duration'] * sfreq)
        t1_onset = int(t1_row['Onset'] * sfreq)
        t1_len = int(t1_row['Duration'] * sfreq)
        t2_onset = int(t2_row['Onset'] * sfreq)
        t2_len = int(t2_row['Duration'] * sfreq)

        # 存储当前trial所有通道的log指数值
        channel_log_indices = []

        for channel in channel_list:
            if channel not in raw.ch_names:
                continue

            #处理T2时期（任务期）
            # 原始信号 - 只处理T2时期
            t2_raw_full = raw.get_data(
                picks=channel,
                start=t2_onset,
                stop=t2_onset + t2_len
            )[0]

            # 单位修正（V → μV）
            if np.max(np.abs(t2_raw_full)) < 1e-3:
                t2_raw_full *= 1e6

            # 优化epoch
            t2_raw, t2_s, t2_e = extract_optimized_epoch(
                t2_raw_full, 0, t2_len, sfreq
            )

            # 1. High-pass filtering (>0.5 Hz)
            t2_hp = apply_high_pass(t2_raw, sfreq, 0.5)

            # 2. Laplacian filtering
            if channel in neighbors_dict:
                t2_all = raw.get_data(
                    start=t2_onset + t2_s,
                    stop=t2_onset + t2_e
                )
                t2_hp = apply_laplacian(
                    t2_hp, channel, t2_all, raw.ch_names, neighbors_dict
                )

            # 3. Band-pass filtering - 分别处理三个频段
            # Theta: 4-8 Hz
            t2_theta = apply_band_pass(t2_hp, sfreq, 4, 8)
            # Alpha: 8-14 Hz
            t2_alpha = apply_band_pass(t2_hp, sfreq, 8, 13)
            # Beta: 13-30 Hz
            t2_beta = apply_band_pass(t2_hp, sfreq, 13, 30)

            # 4. Hilbert transform + 5. Absolute magnitude
            t2_theta_env = np.abs(hilbert(t2_theta))
            t2_alpha_env = np.abs(hilbert(t2_alpha))
            t2_beta_env = np.abs(hilbert(t2_beta))

            # 计算平均包络（功率的替代）
            theta_power = np.mean(t2_theta_env)
            alpha_power = np.mean(t2_alpha_env)
            beta_power = np.mean(t2_beta_env)

            # 避免log(0)或负值
            epsilon = 1e-10

            if index_type == 'attention':
                # Attention只需要theta和beta
                if theta_power > epsilon and beta_power > epsilon:
                    # 计算log值
                    log_theta = np.log(theta_power)
                    log_beta = np.log(beta_power)

                    # log_attention = log(Beta) - log(Theta)
                    log_index = log_beta - log_theta
                    channel_log_indices.append(log_index)

            elif index_type == 'engagement':
                # Engagement需要alpha、theta和beta
                if (theta_power > epsilon and alpha_power > epsilon and
                        beta_power > epsilon and (alpha_power + theta_power) > epsilon):
                    # 计算log值
                    log_theta = np.log(theta_power)
                    log_alpha = np.log(alpha_power)
                    log_beta = np.log(beta_power)
                    log_alpha_theta = np.log(alpha_power + theta_power)

                    # log_engagement = log(Beta) - log(Alpha + Theta)
                    log_index = log_beta - log_alpha_theta
                    channel_log_indices.append(log_index)

        # 如果当前trial有有效数据，取所有通道的中位数作为该trial的指数
        if channel_log_indices:
            trial_log_index = np.median(channel_log_indices)
            trial_log_indices.append(trial_log_index)

    # 如果没有有效的trial，返回NaN
    if not trial_log_indices:
        return np.nan

    # 使用DBSCAN剔除异常trial（可选）
    if len(trial_log_indices) >= 10:
        X = np.array(trial_log_indices).reshape(-1, 1)
        db = DBSCAN(eps=0.5, min_samples=3)  # 更小的eps，因为log值范围较小
        labels = db.fit_predict(X)

        # 保留非异常值
        clean_indices = [
            val for i, val in enumerate(trial_log_indices)
            if labels[i] != -1
        ]

        if clean_indices:
            trial_log_indices = clean_indices

    # 取所有trial的中位数
    median_log_index = np.median(trial_log_indices)

    # 将log指数转换回线性尺度
    linear_index = np.exp(median_log_index)

    # 返回线性值
    return linear_index


#主程序
print(f"\n{'=' * 80}")
print("计算认知指数（针对右手运动T2）- 新pipeline")
print(f"{'=' * 80}")

engagement_values = []
attention_values = []

for run_idx, (edf_path, csv_path) in enumerate(zip(edf_files, csv_files), 1):
    print(f"处理 Run {run_idx}:")

    # 计算Engagement Index - T2版本
    eng_index = calculate_cognitive_index_new_pipeline_T2(
        edf_path, csv_path,
        engagement_channels,
        engagement_neighbors,
        index_type='engagement'
    )
    if not np.isnan(eng_index):
        engagement_values.append(eng_index)
        print(f"  Engagement Index: {eng_index:.4f}")

    # 计算Attention Index - T2版本
    att_index = calculate_cognitive_index_new_pipeline_T2(
        edf_path, csv_path,
        attention_channels,
        attention_neighbors,
        index_type='attention'
    )
    if not np.isnan(att_index):
        attention_values.append(att_index)
        print(f"  Attention Index: {att_index:.4f}")

# 计算总体平均值
if engagement_values:
    mean_engagement = np.mean(engagement_values)
    print(f"\n平均Engagement Index: {mean_engagement:.4f}")
else:
    mean_engagement = np.nan
    print(f"\nEngagement Index: 无有效数据")

if attention_values:
    mean_attention = np.mean(attention_values)
    print(f"平均Attention Index: {mean_attention:.4f}")
else:
    mean_attention = np.nan
    print(f"Attention Index: 无有效数据")

#ERD计算部分（修改为C3和T2）
print("\n" + "=" * 80)
print("正在收集所有run的T2 trial ERD值（C3通道，右手运动）...")
print("=" * 80)

# 1. 收集所有ERD值（C3，T2）
all_erd_values, trial_info = get_all_erd_values_c3(edf_files, csv_files)

if len(all_erd_values) == 0:
    print("错误: 未找到任何有效的T2 trial")
    exit()

print(f"\n总共收集到 {len(all_erd_values)} 个T2 trial的ERD值")

# 2. 清洗异常值
cleaned_erd_values, cleaned_trial_info, outliers = detect_and_remove_outliers_statistical(all_erd_values, trial_info)

if len(cleaned_erd_values) == 0:
    print("警告: 清洗后没有剩余的有效trial")
    exit()

# 3. 计算清洗后的平均值
run_stats = calculate_cleaned_erd_averages(cleaned_trial_info, edf_files)

# 4. 输出结果
print(f"\n{'=' * 80}")
print("清洗后的ERD结果（C3通道，右手运动）")
print(f"{'=' * 80}")

total_mean_erd = np.mean(cleaned_erd_values)
total_std_erd = np.std(cleaned_erd_values)

for run_idx in sorted(run_stats.keys()):
    stats = run_stats[run_idx]
    print(f"Run {run_idx}:")
    print(f"  有效trial数: {stats['n_trials']}")
    print(f"  平均ERD: {stats['mean_erd']:.2f}%")
    print(f"  标准差: {stats['std_erd']:.2f}%")
    print(f"  范围: [{stats['min_erd']:.2f}%, {stats['max_erd']:.2f}%]")

print(f"\n总体统计:")
print(f"  总有效trial数: {len(cleaned_erd_values)}")
print(f"  总体平均ERD: {total_mean_erd:.2f}%")
print(f"  总体标准差: {total_std_erd:.2f}%")
print(f"  总体范围: [{min(cleaned_erd_values):.2f}%, {max(cleaned_erd_values):.2f}%]")

# 5. 输出最终结果
print(f"\n{'=' * 80}")
print("最终输出（C3通道，右手运动T2）")
print(f"{'=' * 80}")

print(f"ERD (C3): {total_mean_erd / 100:.4f}")  # 除以100，去掉百分号
print(f"Engagement Index (新方法): {mean_engagement:.4f}")
print(f"Attention Index (新方法): {mean_attention:.4f}")
