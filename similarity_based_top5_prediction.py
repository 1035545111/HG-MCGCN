"""
基于相似性传播的Top-5 piRNA预测
解决深度学习方法在稀疏数据上的问题
使用相似性网络直接进行预测，确保结果的多样性和合理性
"""

import sys
import os
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt

# 添加src目录到路径
sys.path.append('src')

from src.train_evaluate import ExperimentRunner

class SimilarityBasedTop5Predictor:
    """基于相似性传播的Top-5预测器"""
    
    def __init__(self, disease_sim_weight=0.7, pirna_sim_weight=0.3, 
                 sim_threshold=0.1, decay_factor=0.8, random_noise=0.001):
        self.disease_sim_weight = disease_sim_weight
        self.pirna_sim_weight = pirna_sim_weight
        self.sim_threshold = sim_threshold
        self.decay_factor = decay_factor
        self.random_noise = random_noise
        
    def preprocess_similarity_matrices(self, pirna_sim, disease_sim):
        """预处理相似性矩阵"""
        print("预处理相似性矩阵...")
        
        # 归一化相似性矩阵
        pirna_sim_norm = normalize(pirna_sim.numpy(), norm='l2', axis=1)
        disease_sim_norm = normalize(disease_sim.numpy(), norm='l2', axis=1)
        
        # 应用阈值，过滤弱相似性
        pirna_sim_norm[pirna_sim_norm < self.sim_threshold] = 0
        disease_sim_norm[disease_sim_norm < self.sim_threshold] = 0
        
        # 转换为稀疏矩阵以提高效率
        pirna_sim_sparse = sparse.csr_matrix(pirna_sim_norm)
        disease_sim_sparse = sparse.csr_matrix(disease_sim_norm)
        
        print(f"   piRNA相似性矩阵: {pirna_sim_sparse.shape}, 非零元素: {pirna_sim_sparse.nnz}")
        print(f"   疾病相似性矩阵: {disease_sim_sparse.shape}, 非零元素: {disease_sim_sparse.nnz}")
        
        return pirna_sim_sparse, disease_sim_sparse
    
    def calculate_pirna_centrality(self, pirna_sim_sparse):
        """计算piRNA在网络中的中心性"""
        print("计算piRNA网络中心性...")
        
        # 计算度中心性
        degree_centrality = np.array(pirna_sim_sparse.sum(axis=1)).flatten()
        
        # 计算特征向量中心性的近似（使用度的平方根）
        eigenvector_centrality = np.sqrt(degree_centrality + 1e-8)
        
        # 归一化
        degree_centrality = degree_centrality / (degree_centrality.max() + 1e-8)
        eigenvector_centrality = eigenvector_centrality / (eigenvector_centrality.max() + 1e-8)
        
        # 组合中心性分数
        centrality_scores = 0.6 * degree_centrality + 0.4 * eigenvector_centrality
        
        return centrality_scores
    
    def propagate_associations_via_disease_similarity(self, assoc_matrix, disease_sim_sparse):
        """通过疾病相似性传播关联"""
        print("通过疾病相似性传播关联...")
        
        assoc_np = assoc_matrix.numpy()
        n_pirnas, n_diseases = assoc_np.shape
        
        # 初始化传播后的关联矩阵
        propagated_assoc = assoc_np.copy().astype(float)
        
        for disease_idx in range(n_diseases):
            # 获取与当前疾病相似的疾病
            similar_diseases = disease_sim_sparse[disease_idx].toarray().flatten()
            similar_indices = np.where(similar_diseases > 0)[0]
            
            if len(similar_indices) > 0:
                # 传播关联，权重为相似性 × 衰减因子
                for similar_disease in similar_indices:
                    if similar_disease != disease_idx:
                        similarity = similar_diseases[similar_disease]
                        weight = similarity * self.decay_factor
                        
                        # 传播已知关联
                        known_assoc = assoc_np[:, similar_disease]
                        propagated_assoc[:, disease_idx] += weight * known_assoc
        
        return propagated_assoc
    
    def enhance_with_pirna_similarity(self, propagated_assoc, pirna_sim_sparse):
        """使用piRNA相似性增强预测"""
        print("使用piRNA相似性增强预测...")
        
        n_pirnas, n_diseases = propagated_assoc.shape
        enhanced_scores = propagated_assoc.copy()
        
        for disease_idx in range(n_diseases):
            # 获取当前疾病的已知关联piRNAs
            known_pirnas = np.where(propagated_assoc[:, disease_idx] > 0)[0]
            
            if len(known_pirnas) > 0:
                # 对每个piRNA，计算其与已知相关piRNAs的相似性
                for pirna_idx in range(n_pirnas):
                    if pirna_idx not in known_pirnas:
                        # 计算与已知相关piRNAs的相似性
                        similarities = pirna_sim_sparse[pirna_idx, known_pirnas].toarray().flatten()
                        if len(similarities) > 0:
                            # 加权平均相似性
                            weights = propagated_assoc[known_pirnas, disease_idx]
                            weighted_sim = np.average(similarities, weights=weights + 1e-8)
                            enhanced_scores[pirna_idx, disease_idx] += weighted_sim * self.pirna_sim_weight
        
        return enhanced_scores
    
    def add_disease_specific_factors(self, enhanced_scores, disease_sim_sparse, centrality_scores):
        """添加疾病特异性因子"""
        print("添加疾病特异性因子...")
        
        n_pirnas, n_diseases = enhanced_scores.shape
        final_scores = enhanced_scores.copy()
        
        # 计算每种疾病的特异性因子
        for disease_idx in range(n_diseases):
            # 疾病在网络中的连接度
            disease_degree = disease_sim_sparse[disease_idx].nnz
            disease_factor = 1.0 + 0.1 * (disease_degree / n_diseases)
            
            # 为该疾病添加基于piRNA中心性的先验
            centrality_bonus = centrality_scores * 0.1 * disease_factor
            final_scores[:, disease_idx] += centrality_bonus
            
            # 添加疾病特异性的随机扰动（确保不同疾病有不同模式）
            np.random.seed(disease_idx + 42)  # 确保可重复性
            disease_noise = np.random.normal(0, self.random_noise, n_pirnas)
            final_scores[:, disease_idx] += disease_noise
        
        return final_scores
    
    def predict_top5_for_all_diseases(self, pirna_sim, disease_sim, assoc_matrix):
        """为所有疾病预测Top-5 piRNAs"""
        print("开始基于相似性的Top-5预测...")
        
        # 预处理相似性矩阵
        pirna_sim_sparse, disease_sim_sparse = self.preprocess_similarity_matrices(pirna_sim, disease_sim)
        
        # 计算piRNA中心性
        centrality_scores = self.calculate_pirna_centrality(pirna_sim_sparse)
        
        # 步骤1：通过疾病相似性传播关联
        propagated_assoc = self.propagate_associations_via_disease_similarity(assoc_matrix, disease_sim_sparse)
        
        # 步骤2：使用piRNA相似性增强
        enhanced_scores = self.enhance_with_pirna_similarity(propagated_assoc, pirna_sim_sparse)
        
        # 步骤3：添加疾病特异性因子
        final_scores = self.add_disease_specific_factors(enhanced_scores, disease_sim_sparse, centrality_scores)
        
        # 步骤4：为每种疾病选择Top-5
        print(" 为每种疾病选择Top-5 piRNAs...")
        top5_predictions = {}
        n_diseases = final_scores.shape[1]
        
        for disease_idx in range(n_diseases):
            disease_scores = final_scores[:, disease_idx]
            
            # 获取Top-5 piRNA索引
            top5_indices = np.argsort(disease_scores)[-5:][::-1]
            top5_scores = disease_scores[top5_indices]
            
            top5_predictions[disease_idx] = {
                'pirna_indices': top5_indices.tolist(),
                'scores': top5_scores.tolist(),
                'disease_name': f"Disease_{disease_idx}"
            }
            
            print(f"   疾病 {disease_idx}: Top-5 piRNAs = {top5_indices}, 分数 = {[f'{s:.4f}' for s in top5_scores]}")
        
        return top5_predictions, final_scores

def validate_prediction_quality(top5_predictions):
    """验证预测质量"""
    print("\n 验证预测质量...")
    
    # 收集统计信息
    all_predicted_pirnas = set()
    disease_specific_pirnas = {}
    score_ranges = []
    all_scores = []
    
    for disease_idx, pred_data in top5_predictions.items():
        pirna_indices = pred_data['pirna_indices']
        scores = pred_data['scores']
        
        all_predicted_pirnas.update(pirna_indices)
        disease_specific_pirnas[disease_idx] = set(pirna_indices)
        score_ranges.append(max(scores) - min(scores))
        all_scores.extend(scores)
    
    # 计算质量指标
    total_unique_pirnas = len(all_predicted_pirnas)
    avg_score_range = np.mean(score_ranges)
    score_std = np.std(all_scores)
    
    # 计算疾病间重叠度
    diseases = list(disease_specific_pirnas.keys())
    overlaps = []
    for i in range(len(diseases)):
        for j in range(i+1, len(diseases)):
            overlap = len(disease_specific_pirnas[diseases[i]] & disease_specific_pirnas[diseases[j]])
            overlaps.append(overlap)
    
    avg_overlap = np.mean(overlaps)
    
    print(f"   预测质量评估:")
    print(f"     总共预测的唯一piRNAs: {total_unique_pirnas}")
    print(f"     平均分数范围: {avg_score_range:.4f}")
    print(f"     分数标准差: {score_std:.4f}")
    print(f"     疾病间平均重叠: {avg_overlap:.1f}/5")
    
    # 质量判断
    quality_good = (
        total_unique_pirnas >= 20 and  # 足够的多样性
        avg_score_range >= 0.01 and   # 足够的区分度
        avg_overlap <= 3.0 and        # 不过度重叠
        score_std >= 0.01              # 分数有变化
    )
    
    if quality_good:
        print(f"    预测质量良好")
    else:
        print(f"    预测质量需要改进")
    
    return quality_good, {
        'total_unique_pirnas': total_unique_pirnas,
        'avg_score_range': avg_score_range,
        'score_std': score_std,
        'avg_overlap': avg_overlap
    }

def analyze_with_known_associations(top5_predictions, assoc_matrix):
    """分析预测与已知关联的关系"""
    print("\n 分析预测与已知关联的关系...")
    
    assoc_np = assoc_matrix.numpy()
    known_in_top5 = 0
    novel_predictions = 0
    
    for disease_idx, pred_data in top5_predictions.items():
        pirna_indices = pred_data['pirna_indices']
        
        for pirna_idx in pirna_indices:
            if assoc_np[pirna_idx, disease_idx] == 1:
                known_in_top5 += 1
            else:
                novel_predictions += 1
    
    total_predictions = len(top5_predictions) * 5
    known_ratio = known_in_top5 / total_predictions * 100
    novel_ratio = novel_predictions / total_predictions * 100
    
    print(f"   Top-5中已知关联: {known_in_top5}/{total_predictions} ({known_ratio:.1f}%)")
    print(f"   Top-5中新发现: {novel_predictions}/{total_predictions} ({novel_ratio:.1f}%)")
    
    return known_in_top5, novel_predictions

def save_similarity_based_results(top5_predictions, quality_metrics, known_count, novel_count):
    """保存基于相似性的预测结果"""
    print("\n 保存基于相似性的Top-5预测结果...")
    
    # 确保目录存在
    os.makedirs("training_charts/similarity_top5", exist_ok=True)
    
    # 保存详细预测结果
    predictions_path = "training_charts/similarity_top5/similarity_top5_predictions.json"
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(top5_predictions, f, indent=2, ensure_ascii=False)
    
    # 生成CSV格式
    csv_path = "training_charts/similarity_top5/similarity_top5_predictions.csv"
    csv_data = []
    
    for disease_idx, pred_data in top5_predictions.items():
        for rank, (pirna_idx, score) in enumerate(zip(pred_data['pirna_indices'], pred_data['scores']), 1):
            csv_data.append({
                'Disease_ID': disease_idx,
                'Disease_Name': pred_data['disease_name'],
                'Rank': rank,
                'piRNA_ID': pirna_idx,
                'piRNA_Name': f"piRNA_{pirna_idx}",
                'Prediction_Score': score
            })
    
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)
    

    try:
        # 加载数据
        print("加载数据...")
        runner = ExperimentRunner("dataset1", "dataset1")
        
        pirna_sim = runner.similarity_networks['pirna_sequence']
        disease_sim = runner.similarity_networks['disease_semantic']
        assoc_matrix = runner.association_matrix
        
        n_pirnas = pirna_sim.shape[0]
        n_diseases = disease_sim.shape[0]
        
        print(f"数据加载完成: {n_pirnas} piRNAs, {n_diseases} 疾病")
        
        # 创建预测器
        predictor = SimilarityBasedTop5Predictor(
            disease_sim_weight=0.7,
            pirna_sim_weight=0.3,
            sim_threshold=0.1,
            decay_factor=0.8,
            random_noise=0.001
        )
        
        # 进行预测
        top5_predictions, final_scores = predictor.predict_top5_for_all_diseases(
            pirna_sim, disease_sim, assoc_matrix
        )
        
        # 验证预测质量
        quality_good, quality_metrics = validate_prediction_quality(top5_predictions)
        
        # 分析与已知关联的关系
        known_count, novel_count = analyze_with_known_associations(top5_predictions, assoc_matrix)

        return quality_good
        
    except Exception as e:
        print(f"\n预测失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n 基于相似性的Top-5预测成功完成！")
    else:
        print("\n 预测失败，请检查错误信息")
