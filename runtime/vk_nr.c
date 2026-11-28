// The scene colour into the RGBA16F image DLSS 5's neural renderer reads (runtime/vk_dlaa.c nr_evaluate): the port's
// colour target is R11G11B10 and the community carriers feed RGBA16F, and the model reads the mismatched format as
// garbage. One compute pass, one owned image per size; GENERAL throughout, as the rest of the port keeps its images.
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nr_convert_spv.h"
#include "vk.h"

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout lay;
    VkPipeline pipe;
    VkSampler samp;
    VkImage img;
    VmaAllocation mem;
    VkImageView view;
    uint32_t w, h;
} N;

static int init(void) {
    if (N.tried) return N.ok;
    N.tried = 1;
    VkCtx *c = vk_ctx();
    N.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &N.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof nr_convert_spv, .pCode = nr_convert_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!N.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &N.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &N.lay) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &N.samp) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = N.lay};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &N.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    N.ok = r == VK_SUCCESS;
    if (!N.ok) rt_log("dlss_nr: the colour conversion pipeline could not be created");
    return N.ok;
}

static int ensure_image(uint32_t w, uint32_t h) {
    if (N.img && N.w == w && N.h == h) return 1;
    VkCtx *c = vk_ctx();
    if (N.view) vkDestroyImageView(c->device, N.view, NULL), N.view = VK_NULL_HANDLE;
    if (N.img) vmaDestroyImage(c->vma, N.img, N.mem), N.img = VK_NULL_HANDLE;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                            .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                            .extent = {w, h, 1},
                            .mipLevels = 1,
                            .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_GENERAL};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &N.img, &N.mem, NULL) != VK_SUCCESS) {
        N.img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                .image = N.img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &N.view) != VK_SUCCESS) return 0;
    N.w = w, N.h = h;
    return 1;
}

// Converts src (the scene colour's view) into the owned RGBA16F image and hands both back; 0 on failure.
int vk_nr_convert(VkCommandBuffer cb, VkImageView src, uint32_t w, uint32_t h, VkImage *img, VkImageView *view) {
    if (!init() || !ensure_image(w, h)) return 0;
    VkDescriptorImageInfo si = {N.samp, src, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di = {VK_NULL_HANDLE, N.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &si},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di}};
    float pc[4] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h};
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, N.pipe);
    N.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, N.lay, 0, 2, ws);
    vkCmdPushConstants(cb, N.lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    vkCmdPipelineBarrier2(cb, &dep);
    *img = N.img, *view = N.view;
    return 1;
}
